import csv
import os
from pathlib import Path

import torch
from munch import Munch
from itertools import chain
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data.dataloader import DataLoader
from torch.nn import CTCLoss, CrossEntropyLoss
import torch.nn.functional as F

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    from tensorboardX import SummaryWriter

from fid_kid import calculate_kid_fid
from networks.utils import _info, set_requires_grad, get_scheduler, idx_to_words, rand_clip, cat_words
from networks.BigGAN_networks import Generator, Discriminator
from networks.module import Recognizer, WriterIdentifier, StyleEncoder
from lib.datasets import get_dataset, get_collect_fn, Hdf5Dataset
from lib.alphabet import strLabelConverter, get_lexicon, get_true_alphabet, Alphabets
from lib.utils import get_logger, AverageMeterManager, option_to_string
from lib.pairs import MIN_LETTERS, WriterPairs
from networks.reconstruction import ink_row_loss, other_word_nce, real_word_nce, reconstruction_losses
from networks.wst_loss import ScatteringL1
from networks.fdl import ImageFDL
from networks.rand_dist import prepare_z_dist, prepare_y_dist


class BaseModel(object):
    def __init__(self, opt, log_root='./'):
        self.opt = opt
        self.device = torch.device(opt.device)
        self.models = Munch()
        self.models_ema = Munch()
        self.log_root = log_root
        self.logger = None
        self.writer = None
        alphabet_key = 'rimes_word' if opt.dataset.startswith('rimes') else 'all'
        if opt.dataset == 'spisgan_iam':
            alphabet_key = opt.dataset
        self.alphabet = Alphabets[alphabet_key]
        self.label_converter = strLabelConverter(alphabet_key)
        self.collect_fn = get_collect_fn(opt.training.sort_input)

    def print(self, info):
        if self.logger is None:
            print(info)
        else:
            self.logger.info(info)

    def create_logger(self):
        if self.logger or self.writer:
            return

        if not os.path.exists(self.log_root):
            os.makedirs(self.log_root)
        self.writer = SummaryWriter(log_dir=self.log_root)
        opt_str = option_to_string(self.opt)
        with open(os.path.join(self.log_root, 'config.txt'), 'w') as f:
            f.writelines(opt_str)
        self.logger = get_logger(self.log_root)

    def info(self, extra=None):
        self.print("RUNDIR: {}".format(self.log_root))
        opt_str = option_to_string(self.opt)
        self.print(opt_str)
        for model in self.models.values():
            self.print(_info(model, ret=True))
        if extra is not None:
            self.print(extra)
        self.print('=' * 20)

    def save(self, tag='best', epoch_done=0, **kwargs):
        ckpt = {}
        if len(self.models_ema.values()) == 0:
            for model in self.models.values():
                ckpt[type(model).__name__] = model.state_dict()
        else:
            for model in self.models_ema.values():
                ckpt[type(model).__name__] = model.state_dict()

        for key, val in kwargs.items():
            ckpt[key] = val

        ckpt['Epoch'] = epoch_done
        folder = Path(self.log_root) / self.opt.training.ckpt_dir
        folder.mkdir(parents=True, exist_ok=True)
        tags = [tag]
        if tag == 'last' and epoch_done > 0 and epoch_done % 5 == 0:
            tags.append(f'epoch_{epoch_done:03d}')
        for name in tags:
            path = folder / f'{name}.pth'
            tmp = path.with_suffix('.pth.tmp')
            torch.save(ckpt, tmp)
            os.replace(tmp, path)

    def load(self, ckpt, map_location=None, modules=None):
        if modules is None:
            modules = []
        elif not isinstance(modules, list):
            modules = [modules]

        print('load checkpoint from ', ckpt)
        ckpt = torch.load(ckpt, map_location=map_location or 'cpu', weights_only=True)

        if len(modules) == 0:
            for model in self.models.values():
                model.load_state_dict(ckpt[type(model).__name__])
        else:
            for model in modules:
                model.load_state_dict(ckpt[type(model).__name__])

        return ckpt

    def set_mode(self, mode='eval'):
        for model in self.models.values():
            if mode == 'eval':
                model.eval()
            elif mode == 'train':
                model.train()
            else:
                raise NotImplementedError()

    def validate(self):
        yield NotImplementedError()

    def train(self):
        yield NotImplementedError()


def ramped_share(epoch, ramp_epochs, share):
    """0 in epoch 1, then a straight line up to share in epoch ramp_epochs + 1.

    Before the encoder has learned anything it gives all writers the same style, so they would share one seed.
    """
    return share * min(1., (epoch - 1) / ramp_epochs) if ramp_epochs else share


class AdversarialModel(BaseModel):
    def __init__(self, opt, log_root='./'):
        super(AdversarialModel, self).__init__(opt, log_root)

        device = self.device
        self.lexicon = get_lexicon(self.opt.training.lexicon,
                                   get_true_alphabet(opt.dataset),
                                   max_length=self.opt.training.max_word_len)
        self.max_valid_image_width = self.opt.char_width * self.opt.training.max_word_len
        if not self.lexicon:
            raise ValueError("Training lexicon empty. Run from the repository root.")
        if opt.GenModel.get("local_style", False) != opt.EncModel.get("local_style", False):
            raise ValueError("Encoder and generator local_style switches must match")
        self.noise_dim = self.opt.GenModel.style_dim - self.opt.EncModel.style_dim

        generator = Generator(**opt.GenModel).to(device)
        if generator.seed_style is not None and generator.z_chunk_size != self.noise_dim:
            raise ValueError("seed_from_style needs the first generator chunk to be exactly the noise")
        style_encoder = StyleEncoder(**opt.EncModel).to(device)
        writer_identifier = WriterIdentifier(**opt.WidModel).to(device)
        discriminator = Discriminator(**opt.DiscModel).to(device)
        recognizer = Recognizer(**opt.OcrModel).to(device)
        self.models = Munch(
            G=generator,
            D=discriminator,
            R=recognizer,
            E=style_encoder,
            W=writer_identifier
        )

        self.ctc_loss = CTCLoss(zero_infinity=True, reduction='mean')
        self.classify_loss = CrossEntropyLoss()

    def encode_reference(self, images, widths, training=False, trace=None):
        return self.models.E(images, widths, self.models.W.cnn_backbone,
                             vae_mode=training, return_local=True, trace=trace)

    def generate_training_pair(self, images, widths, labels, lengths, reconstruct=None, others=None):
        # Only reference generation uses local conditioning. E(fake) for
        # latent reconstruction still returns the original global mean.
        # others: (images, widths) of another word by each writer. The words in reconstruct are then
        # written from these, so G never sees the image they are compared with.
        z = self.z.sample_()
        random_images = self.models.G(z, labels, lengths)
        (style, mu, logvar), local = self.encode_reference(images, widths, training=True)
        noise = torch.randn(images.size(0), self.noise_dim, device=images.device)
        latent = torch.cat((noise, style), -1)
        conditioned = self.models.G(latent, labels, lengths, local)
        if reconstruct is not None:
            if others is not None:
                (style, _, _), local = self.encode_reference(*others, training=True)
                latent = torch.cat((noise, style), -1)
            rec = self.models.G(latent, *reconstruct, local)
            return random_images, conditioned, mu, logvar, z, rec
        return random_images, conditioned, mu, logvar, z

    def train(self, resume=None, max_steps=None):
        self.create_logger()
        self.info()

        def KLloss(mu, logvar):
            return torch.mean(-0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp(), dim=1), dim=0)

        opt = self.opt
        self.z = prepare_z_dist(opt.training.batch_size, opt.GenModel.style_dim, self.device,
                                seed=self.opt.seed)
        self.y = prepare_y_dist(opt.training.batch_size, len(self.lexicon), "cpu", seed=self.opt.seed)

        nce_target = opt.training.get('writer_nce_target', 'same')
        if nce_target not in ('same', 'other'):
            raise ValueError("writer_nce_target must be 'same' or 'other'")
        real_nce_weight = float(opt.training.get('lambda_writer_nce_real', 0))
        if real_nce_weight < 0 or not np.isfinite(real_nce_weight):
            raise ValueError("lambda_writer_nce_real must be finite and non-negative")
        use_real_nce = real_nce_weight > 0
        use_other_nce = nce_target == 'other' and float(opt.training.get('lambda_writer_nce', 0)) > 0
        rec_reference = opt.training.get('rec_reference', 'same')
        if rec_reference not in ('same', 'other'):
            raise ValueError("rec_reference must be 'same' or 'other'")
        use_other_reference = rec_reference == 'other'
        if use_other_reference and use_other_nce:
            raise ValueError("rec_reference and writer_nce_target cannot both be 'other': "
                             "G would be compared with the word it reads")
        if use_other_reference and float(opt.training.get('lambda_wst', 0)) > 0:
            raise ValueError("lambda_wst compares pixels and needs rec_reference 'same'")
        rec_to_critics = opt.training.get('rec_to_critics', False)
        if type(rec_to_critics) is not bool:
            raise ValueError("rec_to_critics must be true or false")
        need_pairs = use_real_nce or use_other_nce or use_other_reference
        train_set = get_dataset(opt.dataset, opt.training.dset_split)
        if need_pairs:
            if opt.training.sort_input:
                raise ValueError("Writer pairs do not support training.sort_input")
            train_set = WriterPairs(train_set)
        min_width = MIN_LETTERS * opt.char_width
        self.train_loader = DataLoader(
            train_set,
            batch_size=opt.training.batch_size,
            shuffle=True,
            collate_fn=WriterPairs.collect_fn if need_pairs else self.collect_fn,
            num_workers=opt.training.get("workers", 2),
            drop_last=True
        )

        if len(self.train_loader) == 0:
            raise ValueError("No complete training batch")
        self.preview_data = None
        if opt.training.sample_iter_val:
            from evaluation import pairs_for
            split = opt.training.get('preview_split', opt.training.dset_split)
            self.preview_data = get_dataset(opt.dataset, split)
            self.preview_pairs = pairs_for(self.preview_data, 'cross', opt.seed,
                                           limit=opt.training.sample_nrow)

        self.optimizers = Munch(
            G=torch.optim.Adam(chain(self.models.G.parameters(), self.models.E.parameters()),
                               lr=opt.training.lr, betas=(opt.training.adam_b1, opt.training.adam_b2)),
            D=torch.optim.Adam(
                chain(self.models.D.parameters(), self.models.R.parameters(), self.models.W.parameters()),
                lr=opt.training.lr, betas=(opt.training.adam_b1, opt.training.adam_b2)),
        )

        self.lr_schedulers = Munch(
            G=get_scheduler(self.optimizers.G, opt.training),
            D=get_scheduler(self.optimizers.D, opt.training)
        )

        wst_weight = float(opt.training.get('lambda_wst', 0))
        if not np.isfinite(wst_weight) or wst_weight < 0:
            raise ValueError("lambda_wst must be finite and non-negative")
        wst = ScatteringL1(opt.training.get('wst_j', 2), opt.training.get('wst_l', 8)) if wst_weight else None
        rec_weights = {k: float(opt.training.get('lambda_' + k, 0))
                       for k in ('writer_nce', 'ctc_fm', 'letter_pull', 'letter_push', 'ink_rows', 'fdl')}
        temperature = float(opt.training.get('writer_nce_temperature', 0.1))
        if any(v < 0 or not np.isfinite(v) for v in rec_weights.values()):
            raise ValueError("Reconstruction weights must be finite and non-negative")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("writer_nce_temperature must be finite and positive")
        fdl = ImageFDL().to(self.device) if rec_weights['fdl'] else None
        letter_weight = rec_weights['letter_pull'] > 0 or rec_weights['letter_push'] > 0
        letter_align = opt.training.get('letter_align', 'equal')
        if letter_align not in ('equal', 'ctc'):
            raise ValueError("letter_align must be 'equal' or 'ctc'")
        # Both letter terms are logged, also when one of them has weight 0.
        rec_metrics = [k for k, v in rec_weights.items() if v or (letter_weight and k.startswith('letter_'))]
        if use_real_nce:
            rec_metrics.append('writer_nce_real')
        if rec_to_critics:
            rec_metrics.append('rec_disc_loss')
        wst_metrics = ['wst_s1', 'wst_s2', 'wst_total'] if wst is not None else []
        self.averager_meters = AverageMeterManager(['adv_loss', 'fake_disc_loss',
                                                    'real_disc_loss', 'info_loss',
                                                    'fake_ctc_loss', 'real_ctc_loss',
                                                    'fake_wid_loss', 'real_wid_loss',
                                                    'kl_loss', 'gp_ctc', 'gp_info', 'gp_wid'] + wst_metrics + rec_metrics)
        device = self.device

        warmup = opt.training.get('ctc_warmup_epochs', 0)
        if type(warmup) is not int or warmup < 0:
            raise ValueError("training.ctc_warmup_epochs must be a non-negative integer")
        seed_ramp = opt.training.get('seed_ramp_epochs', 0)
        if type(seed_ramp) is not int or seed_ramp < 0:
            raise ValueError("training.seed_ramp_epochs must be a non-negative integer")
        ctc_len_scale = 8
        history = []
        iter_count = 0
        start = 1
        if resume:
            state = self.load(resume)
            if 'optimizers' not in state:
                raise ValueError("Training requires resume.pth with optimizer states")
            if state['Epoch'] >= opt.training.epochs:
                raise ValueError("--epochs must exceed the completed epoch in resume.pth")
            for name in self.optimizers:
                self.optimizers[name].load_state_dict(state['optimizers'][name])
                self.lr_schedulers[name].load_state_dict(state['schedulers'][name])
            start = state['Epoch'] + 1
            iter_count = state['iteration']
            history = state.get('eval_history', [])
            if history and opt.training.get('validate_during_training', True):
                # Preserve the previous winner across multiple Kaggle sessions.
                import shutil
                previous = Path(resume).with_name('best.pth')
                current = Path(self.log_root) / opt.training.ckpt_dir / 'best.pth'
                if previous.is_file() and previous.resolve() != current.resolve():
                    current.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(previous, current.with_suffix('.pth.tmp'))
                    current.with_suffix('.pth.tmp').replace(current)
            torch.set_rng_state(state['rng'])
            if self.device.type == "cuda" and state.get('cuda_rng') is not None:
                torch.cuda.set_rng_state(state['cuda_rng'], self.device)
            ns = state['numpy_rng']
            np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
            del state
        first_iteration = iter_count
        for epoch in range(start, self.opt.training.epochs + 1):
            use_fake_ctc = epoch > warmup
            use_ctc_fm = use_fake_ctc and rec_weights['ctc_fm'] > 0
            use_writer_nce = rec_weights['writer_nce'] > 0
            # Wait with CTC: single letters need a writer network that has learned some style.
            use_letters = use_fake_ctc and letter_weight
            use_ink_rows = rec_weights['ink_rows'] > 0
            need_rec = (rec_to_critics or use_ctc_fm or use_writer_nce or use_letters or use_ink_rows
                        or fdl is not None or wst is not None)
            self.print(f"Epoch {epoch} | CTC-real ON | CTC-fake {'ON' if use_fake_ctc else 'OFF'} "
                       f"(starts at epoch {warmup + 1})")
            if self.models.G.seed_style is not None:
                share = ramped_share(epoch, seed_ramp, opt.GenModel.get('seed_style_share', 0.8))
                self.models.G.set_seed_share(share)
                self.print(f"Epoch {epoch} | Letter seeds: {share:.0%} writer style, {1 - share:.0%} noise")
            for i, (imgs, img_lens, lbs, lb_lens, wids, *others) in enumerate(self.train_loader):
                #############################
                # Prepare inputs & Network Forward
                #############################
                self.set_mode('train')
                real_imgs, real_img_lens, real_wids = imgs.to(device), img_lens.to(device), wids.to(device)
                real_lbs, real_lb_lens = lbs.to(device), lb_lens.to(device)
                # Another real word by each writer: (images, widths), empty when no loss needs it.
                others = [v.to(device) for v in others]

                #############################
                # Optimizing Recognizer & Writer Identifier & Discriminator
                #############################
                self.optimizers.D.zero_grad()
                set_requires_grad([self.models.G, self.models.E], False)
                set_requires_grad([self.models.R, self.models.D, self.models.W], True)

                ### Compute CTC loss for real samples###
                real_ctc = self.models.R(real_imgs)
                real_ctc_lens = real_img_lens // ctc_len_scale
                real_ctc_loss = self.ctc_loss(real_ctc, real_lbs, real_ctc_lens, real_lb_lens)
                self.averager_meters.update('real_ctc_loss', real_ctc_loss.item())

                clip_imgs, clip_img_lens = rand_clip(real_imgs, real_img_lens)
                real_nce = real_imgs.new_zeros(())
                if use_real_nce:
                    real_nce, wid_features = real_word_nce(
                        self.models.W, (clip_imgs, clip_img_lens), rand_clip(*others), real_wids,
                        temperature, real_img_lens >= min_width)
                    real_wid_logits = self.models.W.linear_wid(wid_features)
                    self.averager_meters.update('writer_nce_real', real_nce.item())
                else:
                    real_wid_logits = self.models.W(clip_imgs, clip_img_lens)
                real_wid_loss = self.classify_loss(real_wid_logits, real_wids)
                self.averager_meters.update('real_wid_loss', real_wid_loss.item())

                with torch.no_grad():
                    sampled_words = idx_to_words(self.y.sample_().tolist(), self.lexicon, self.opt.training.capitalize_ratio)
                    fake_lbs, fake_lb_lens = self.label_converter.encode_batch(sampled_words)
                    fake_lbs, fake_lb_lens = fake_lbs.to(device).detach(), fake_lb_lens.to(device).detach()

                    # HiGAN+ also shows D the rewritten words: the same texts as the real images.
                    reconstruction = (real_lbs.long(), real_lb_lens) if rec_to_critics else None
                    fake_imgs, style_imgs, _, _, _, *rec = self.generate_training_pair(
                        real_imgs, real_img_lens, fake_lbs, fake_lb_lens, reconstruction,
                        others if use_other_reference and rec_to_critics else None)

                    cat_fake_imgs = cat_words(fake_imgs, style_imgs, *rec)
                    cat_fake_lb_lens = torch.cat([fake_lb_lens] * 2 + [real_lb_lens] * len(rec))
                    cat_fake_img_lens = cat_fake_lb_lens * self.opt.char_width

                ### Compute discriminative loss for real & fake samples ###
                fake_disc = self.models.D(cat_fake_imgs.detach(), cat_fake_img_lens, cat_fake_lb_lens)
                fake_disc_loss = torch.mean(F.relu(1.0 + fake_disc))
                if rec_to_critics:
                    rec_disc = fake_disc[2 * len(fake_imgs):].detach()
                    self.averager_meters.update('rec_disc_loss', F.relu(1.0 + rec_disc).mean().item())

                real_disc= self.models.D(real_imgs, real_img_lens, real_lb_lens)
                real_disc_loss = torch.mean(F.relu(1.0 - real_disc))

                disc_loss = real_disc_loss + fake_disc_loss
                self.averager_meters.update('real_disc_loss', real_disc_loss.item())
                self.averager_meters.update('fake_disc_loss', fake_disc_loss.item())

                d_loss = real_ctc_loss + disc_loss + real_wid_loss + real_nce_weight * real_nce
                if not torch.isfinite(d_loss):
                    raise FloatingPointError(f"Non-finite discriminator loss at iteration {iter_count}")
                d_loss.backward()
                self.optimizers.D.step()

                #############################
                # Optimizing Generator
                #############################
                if iter_count % self.opt.training.num_critic_train == 0:
                    self.optimizers.G.zero_grad()
                    set_requires_grad([self.models.D, self.models.R, self.models.W], False)
                    set_requires_grad([self.models.G, self.models.E], True)

                    ##########################
                    # Prepare Fake Inputs
                    ##########################
                    sampled_words = idx_to_words(self.y.sample_().tolist(), self.lexicon, self.opt.training.capitalize_ratio)
                    fake_lbs, fake_lb_lens = self.label_converter.encode_batch(sampled_words)
                    fake_lbs, fake_lb_lens = fake_lbs.to(device).detach(), fake_lb_lens.to(device).detach()
                    fake_img_lens = fake_lb_lens * self.opt.char_width

                    reconstruction = (real_lbs.long(), real_lb_lens) if need_rec else None
                    fake_imgs, style_imgs, enc_mu, enc_logvar, z, *rec = self.generate_training_pair(
                        real_imgs, real_img_lens, fake_lbs, fake_lb_lens, reconstruction,
                        others if use_other_reference else None)
                    style_img_lens = fake_lb_lens * self.opt.char_width

                    ### Concatenating all generated images in a batch ###
                    # The rewritten words go to D, the recognizer and the writer classifier too, as in HiGAN+.
                    judged = rec if rec_to_critics else []
                    cat_fake_imgs = cat_words(fake_imgs, style_imgs, *judged)
                    cat_fake_lb_lens = torch.cat([fake_lb_lens] * 2 + [real_lb_lens] * len(judged))
                    cat_fake_img_lens = cat_fake_lb_lens * self.opt.char_width

                    ###################################################
                    # Calculating G Losses
                    ####################################################
                    ### deal with fake samples ###
                    ### Compute Adversarial loss ###
                    cat_fake_disc = self.models.D(cat_fake_imgs, cat_fake_img_lens, cat_fake_lb_lens)
                    adv_loss = -torch.mean(cat_fake_disc)

                    ### Latent Style Reconstruction ###
                    styles = self.models.E(fake_imgs, fake_img_lens, self.models.W.cnn_backbone)
                    info_loss = torch.mean(torch.abs(styles - z[:, -self.opt.EncModel.style_dim:].detach()))

                    ### Writer Identify Loss ###
                    recn_wid_logits = self.models.W(
                        cat_words(style_imgs, *judged),
                        torch.cat([style_img_lens] + [real_lb_lens * self.opt.char_width] * len(judged)))
                    fake_wid_loss = self.classify_loss(recn_wid_logits, real_wids.repeat(1 + len(judged)))

                    ### KL-Divergence Loss ###
                    kl_loss = KLloss(enc_mu, enc_logvar)

                    ### Gradient balance ###
                    grad_fake_adv = torch.autograd.grad(adv_loss, cat_fake_imgs, create_graph=True, retain_graph=True)[0]
                    grad_fake_info = torch.autograd.grad(info_loss, fake_imgs, create_graph=True, retain_graph=True)[0]
                    grad_fake_wid = torch.autograd.grad(fake_wid_loss, recn_wid_logits, create_graph=True, retain_graph=True)[0]

                    std_grad_adv = torch.std(grad_fake_adv)
                    # Skip the entire fake OCR pass during warmup, including BN updates.
                    weighted_ctc = adv_loss.new_zeros(())
                    if use_fake_ctc:
                        logits = self.models.R(cat_fake_imgs)
                        texts = cat_words(*[v.long() for v in [fake_lbs] * 2 + [real_lbs] * len(judged)], value=0)
                        fake_ctc_loss = self.ctc_loss(logits, texts,
                                                      cat_fake_img_lens // ctc_len_scale, cat_fake_lb_lens)
                        grad_ocr = torch.autograd.grad(fake_ctc_loss, logits, retain_graph=True)[0]
                        gp_ctc = (std_grad_adv / (grad_ocr.std() + 1e-8)).detach() + 1
                        gp_ctc.clamp_max_(100)
                        weighted_ctc = gp_ctc * fake_ctc_loss
                        self.averager_meters.update('gp_ctc', gp_ctc.item())
                        self.averager_meters.update('fake_ctc_loss', fake_ctc_loss.item())

                    gp_info = torch.div(std_grad_adv, torch.std(grad_fake_info) + 1e-8).detach() + 1
                    gp_info.clamp_max_(50)
                    gp_wid = torch.div(std_grad_adv, torch.std(grad_fake_wid) + 1e-8).detach() + 1
                    gp_wid.clamp_max_(10)
                    self.averager_meters.update('gp_info', gp_info.item())
                    self.averager_meters.update('gp_wid', gp_wid.item())

                    g_loss = 2 * adv_loss + \
                             weighted_ctc + \
                             gp_info * info_loss + \
                             gp_wid * fake_wid_loss + \
                             self.opt.training.lambda_kl * kl_loss
                    if wst is not None:
                        if not torch.equal(real_img_lens, real_lb_lens * opt.char_width):
                            raise ValueError("WST requires aligned reference and reconstructed word widths")
                        s1, s2 = wst(real_imgs, rec[0], real_img_lens)
                        wst_total = s1 + s2
                        g_loss = g_loss + wst_weight * wst_total
                        for key, value in zip(wst_metrics, (s1, s2, wst_total)):
                            self.averager_meters.update(key, value.item())
                    if use_ink_rows:
                        ink = ink_row_loss(rec[0], real_imgs, real_img_lens)
                        g_loss = g_loss + rec_weights['ink_rows'] * ink
                        self.averager_meters.update('ink_rows', ink.item())
                    if fdl is not None:
                        frequency = fdl(rec[0], real_imgs, real_img_lens)
                        g_loss = g_loss + rec_weights['fdl'] * frequency
                        self.averager_meters.update('fdl', frequency.item())
                    if use_writer_nce and use_other_nce:
                        # Both the new word and the rewritten one, against a word G has not seen.
                        nce = other_word_nce(
                            self.models.W, others, [(style_imgs, style_img_lens), (rec[0], real_img_lens)],
                            real_wids, temperature, min_width)
                        g_loss = g_loss + rec_weights['writer_nce'] * nce
                        self.averager_meters.update('writer_nce', nce.item())
                    use_same_nce = use_writer_nce and not use_other_nce
                    if use_ctc_fm or use_same_nce or use_letters:
                        losses = reconstruction_losses(
                            real_imgs, rec[0], real_img_lens, real_lbs, real_lb_lens, opt.char_width,
                            recognizer=self.models.R if use_ctc_fm else None,
                            writer=self.models.W if use_same_nce or use_letters else None,
                            writer_ids=real_wids, temperature=temperature,
                            word_style=use_same_nce, letters=use_letters,
                            aligner=self.models.R if use_letters and letter_align == 'ctc' else None)
                        for name, value in losses.items():
                            g_loss = g_loss + rec_weights[name] * value
                            self.averager_meters.update(name, value.item())
                    if not torch.isfinite(g_loss):
                        raise FloatingPointError(f"Non-finite generator loss at iteration {iter_count}")
                    g_loss.backward()
                    self.averager_meters.update('adv_loss', adv_loss.item())
                    self.averager_meters.update('info_loss', info_loss.item())
                    self.averager_meters.update('fake_wid_loss', fake_wid_loss.item())
                    self.averager_meters.update('kl_loss', kl_loss.item())
                    self.optimizers.G.step()

                if iter_count % self.opt.training.print_iter_val == 0:
                    meter_vals = self.averager_meters.eval_all()
                    self.averager_meters.reset_all()
                    info = "[%3d|%3d]-[%4d|%4d] G:%.4f D-fake:%.4f D-real:%.4f " \
                           "CTC-fake:%s CTC-real:%.4f Wid-fake:%.4f Wid-real:%.4f " \
                           "Recn-z:%.4f Kl:%.4f" \
                           % (epoch, self.opt.training.epochs,
                              iter_count % len(self.train_loader), len(self.train_loader),
                              meter_vals['adv_loss'],
                              meter_vals['fake_disc_loss'], meter_vals['real_disc_loss'],
                              f"{meter_vals['fake_ctc_loss']:.4f}" if use_fake_ctc else "OFF",
                              meter_vals['real_ctc_loss'],
                              meter_vals['fake_wid_loss'], meter_vals['real_wid_loss'],
                              meter_vals['info_loss'], meter_vals['kl_loss'])
                    if wst is not None:
                        info += (f" WST-S1:{meter_vals['wst_s1']:.6f} WST-S2:{meter_vals['wst_s2']:.6f}"
                                 f" WST:{meter_vals['wst_total']:.6f}")
                    if rec_to_critics:
                        info += f" D-rec:{meter_vals['rec_disc_loss']:.4f}"
                    if use_writer_nce:
                        info += f" Writer-NCE:{meter_vals['writer_nce']:.5f}"
                    if use_ink_rows:
                        info += f" Ink-rows:{meter_vals['ink_rows']:.3f}"
                    if fdl is not None:
                        info += f" FDL:{meter_vals['fdl']:.3f}"
                    if use_real_nce:
                        info += f" Writer-NCE-real:{meter_vals['writer_nce_real']:.5f}"
                    if use_letters:
                        info += (f" Letter-pull:{meter_vals['letter_pull']:.4f}"
                                 f" Letter-push:{meter_vals['letter_push']:.4f}")
                    elif letter_weight:
                        info += " Letter:OFF"
                    if use_ctc_fm:
                        info += f" CTC-FM:{meter_vals['ctc_fm']:.5f}"
                    elif rec_weights['ctc_fm']:
                        info += " CTC-FM:OFF"
                    self.print(info)

                    if self.writer:
                        for key, val in meter_vals.items():
                            if not use_fake_ctc and key in ('gp_ctc', 'fake_ctc_loss', 'ctc_fm', 'letter_pull', 'letter_push'):
                                continue
                            self.writer.add_scalar('loss/%s' % key, val, iter_count + 1)

                iter_count += 1
                interval = opt.training.sample_iter_val
                if interval and iter_count % interval == 0:
                    self.sample_images(iter_count)
                if max_steps and iter_count - first_iteration >= max_steps:
                    break

            if opt.training.get("validate_during_training", True):
                self.evaluate_epoch(epoch, history)
            for scheduler in self.lr_schedulers.values():
                scheduler.step()
            ns = np.random.get_state()
            self.save('last', epoch, evaluation=history[-1] if history and history[-1]['epoch'] == epoch else None)
            self.save('resume', epoch, iteration=iter_count, eval_history=history,
                      best_kid=self._best_full_kid(history, history[-1]['samples']) if history else float('inf'),
                      optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
                      schedulers={k: v.state_dict() for k, v in self.lr_schedulers.items()},
                      rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None,
                      numpy_rng=(ns[0], ns[1].tolist(), *ns[2:]))
            self.print(f"Saved epoch {epoch} at step {iter_count}")
            if max_steps and iter_count - first_iteration >= max_steps:
                break
        self.writer.close()
        if opt.training.get("validate_during_training", True) and not max_steps:
            self.export_best_test(history)

    def sample_images(self, iteration_done=0):
        from evaluation import save_preview
        folder = Path(self.log_root) / self.opt.training.sample_dir
        save_preview(self, self.preview_data, folder / f"iter_{iteration_done}.png",
                     self.opt.training.sample_nrow, self.opt.seed, pairs=self.preview_pairs)

    def image_generator(self, source_dloader, style_guided=True):
        device = self.device

        with torch.no_grad():
            for style_imgs, style_img_lens, style_lbs, style_lb_lens, style_wids in source_dloader:
                content_lbs, content_lb_lens = style_lbs.to(device), style_lb_lens.to(device)

                if style_guided:
                    enc_styles, local = self.encode_reference(style_imgs.to(device), style_img_lens.to(device))
                    noises = torch.randn((style_imgs.size(0), self.opt.GenModel.style_dim
                                          - self.opt.EncModel.style_dim)).float().to(device)
                    enc_z = torch.cat([noises, enc_styles], dim=-1)
                else:
                    enc_z = torch.randn(style_imgs.size(0), self.opt.GenModel.style_dim).to(device)

                fake_imgs = self.models.G(enc_z, content_lbs.long(), content_lb_lens.long(), local if style_guided else None)
                fake_img_lens = content_lb_lens * self.opt.char_width
                yield fake_imgs, fake_img_lens, content_lbs, content_lb_lens, style_wids.to(device)


    def _best_full_kid(self, history, count):
        return min((r['KID'] for r in history if r['scope'] == 'full'
                    and r['samples'] == count and r['seed'] == self.opt.seed), default=float('inf'))

    def evaluate_epoch(self, epoch, history):
        scope = 'full'
        generation_rng = {}
        seed = self.opt.seed
        # Keep reference selection, generator noise and KID sampling reproducible
        # without changing the RNG state used by the next training epoch.
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                np.random.seed(seed)
                scores, count = self._validation_scores(True, generation_rng)
        finally:
            np.random.set_state(numpy_state)

        metrics = {key: float(value) for key, value in scores.items()}
        row = dict(epoch=epoch, scope=scope, samples=count, seed=seed, **metrics)
        best = metrics['KID'] < self._best_full_kid(history, count)
        history.append(row)
        path = Path(self.log_root) / 'eval_history.csv'
        tmp = path.with_suffix('.csv.tmp')
        with tmp.open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        tmp.replace(path)
        self.print(f"[Epoch {epoch}/{self.opt.training.epochs}] {scope} n={count} | "
                   f"FID: {metrics['FID']:.6f} | KID (x100): {metrics['KID']:.6f} | {path}")
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(f'valid/{scope}/{key}', value, epoch)

        if best:
            self.save('best', epoch, evaluation=row, generation_rng=generation_rng, **metrics)

    @torch.no_grad()
    def export_best_test(self, history):
        """Run only after last/resume have been saved. Leave best loaded for auto_eval."""
        from evaluation import save_best_comparisons, save_test_archive, save_replication_preview, comparison_pairs
        count = history[-1]['samples']
        best_kid = self._best_full_kid(history, count)
        best = next(row for row in history if row['scope'] == 'full'
                    and row['samples'] == count and row['seed'] == self.opt.seed
                    and row['KID'] == best_kid)
        path = Path(self.log_root) / self.opt.training.ckpt_dir / 'best.pth'
        if not path.exists():
            raise FileNotFoundError(f"Need best.pth from epoch {best['epoch']} alongside resume.pth: {path}")
        state = self.load(path)
        if state.get('evaluation') != best:
            raise ValueError(f"Checkpoint {path} does not match best evaluation {best}")
        rng = state.get('generation_rng')
        del state
        self.set_mode('eval')
        name = self.opt.valid.dset_name or self.opt.dataset
        source = get_dataset(name.removesuffix('_org'), 'test')
        if len(source) != count or self.opt.valid.dset_split != 'test':
            raise ValueError('Best evaluation must cover the full test split')
        loader = self._source_loader(source)
        folder = Path(self.log_root) / self.opt.training.sample_dir
        with torch.random.fork_rng():
            if rng:
                torch.set_rng_state(rng['cpu'])
            else:
                self.print("Legacy best checkpoint: regenerating with the configured seed")
                torch.manual_seed(self.opt.seed)
            archive = save_test_archive(self, source, self.image_generator(loader, True),
                                        folder, best)
        self.print(f"Best epoch {best['epoch']} | {count} test images: {archive}")

        rows = self.opt.valid.get('num_previews', 12)
        if rows > 0:
            pairs = comparison_pairs(source, self.opt.seed)[:rows]
            if pairs:
                save_replication_preview(source, folder, best['epoch'], pairs)
            path = save_best_comparisons(self, source, folder, best['epoch'], rows)
            self.print(f"Reference / ground truth / generated: {path}")

    def validate(self, guided=True):
        scores, _ = self._validation_scores(guided)
        return scores

    def _source_loader(self, source):
        return DataLoader(source, collate_fn=self.collect_fn, batch_size=self.opt.valid.batch_size,
                          shuffle=False, num_workers=self.opt.training.get('workers', 2))

    def _validation_scores(self, guided, generation_rng=None):
        self.set_mode('eval')
        dset_name = self.opt.valid.dset_name if self.opt.valid.dset_name \
                    else self.opt.dataset
        dset = get_dataset(dset_name, self.opt.valid.dset_split)
        source = get_dataset(dset_name.removesuffix('_org'), self.opt.valid.dset_split)
        if len(dset) != len(source):
            raise ValueError("Real and reference datasets must have matching lengths")
        dloader = DataLoader(
            dset,
            collate_fn=Hdf5Dataset.metric_collect_fn,
            batch_size=self.opt.valid.batch_size,
            shuffle=False,
            num_workers=self.opt.training.get('workers', 2)
        )
        source_dloader = self._source_loader(source)

        def generate():
            # Inception construction and the real loader consume RNG first.
            # Replay from here so export uses the same CPU noise without rerunning FID.
            if generation_rng is not None:
                generation_rng['cpu'] = torch.get_rng_state()
            yield from self.image_generator(source_dloader, guided)

        generator = generate()
        fid_kid = calculate_kid_fid(self.opt.valid, dloader, generator, self.max_valid_image_width, self.device)
        return fid_kid, len(dset)

    def eval_interp(self):
        self.set_mode('eval')

        with torch.no_grad():
            interp_num = self.opt.test.interp_num
            nrow, ncol = 1, interp_num
            while True:
                text = input('input text: ')
                if len(text) == 0:
                    break

                fake_lbs = self.label_converter.encode(text)
                fake_lbs = torch.LongTensor(fake_lbs)
                fake_lb_lens = torch.IntTensor([len(text)])

                style0 = torch.randn((1, self.opt.EncModel.style_dim))
                style1 = torch.randn(style0.size())
                noise = torch.randn((1, self.noise_dim)).repeat(interp_num, 1).to(self.device)

                styles = [torch.lerp(style0, style1, i / (interp_num - 1)) for i in range(interp_num)]
                styles = torch.cat(styles, dim=0).float().to(self.device)
                styles = torch.cat([noise, styles], dim=1).to(self.device)

                fake_lbs, fake_lb_lens = fake_lbs.repeat(nrow * ncol, 1).to(self.device),\
                                         fake_lb_lens.repeat(nrow * ncol).to(self.device)
                gen_imgs = self.models.G(styles, fake_lbs, fake_lb_lens)
                gen_imgs = (1 - gen_imgs).squeeze().cpu().numpy() * 127
                plt.figure()
                for i in range(nrow * ncol):
                    plt.subplot(nrow, ncol, i + 1)
                    plt.imshow(gen_imgs[i], cmap='gray')
                    plt.axis('off')
                plt.tight_layout()
                plt.show()

    def eval_style(self):
        self.set_mode('eval')

        tst_loader = DataLoader(
            get_dataset(self.opt.dataset, self.opt.training.dset_split),
            batch_size=self.opt.test.nrow,
            shuffle=True,
            collate_fn=self.collect_fn
        )

        with torch.no_grad():
            nrow, ncol = self.opt.test.nrow, 2
            while True:
                text = input('input text: ')
                if len(text) == 0:
                    break

                texts = text.split(' ')
                ncol = len(texts)
                batch = next(iter(tst_loader))
                imgs, img_lens, lbs, lb_lens, wids = batch
                real_imgs, real_img_lens = imgs.to(self.device), img_lens.to(self.device)
                if len(texts) == 1:
                    fake_lbs = self.label_converter.encode(texts)
                    fake_lbs = torch.LongTensor(fake_lbs)
                    fake_lb_lens = torch.IntTensor([len(texts[0])])
                else:
                    fake_lbs, fake_lb_lens = self.label_converter.encode(texts)

                fake_lbs = fake_lbs.repeat(nrow, 1).to(self.device)
                fake_lb_lens = fake_lb_lens.repeat(nrow,).to(self.device)
                enc_styles, local = self.encode_reference(real_imgs, real_img_lens)
                enc_styles = enc_styles.repeat_interleave(ncol, 0)
                if local is not None:
                    local = local.repeat_interleave(ncol, 0)
                noises = torch.randn((nrow, self.noise_dim)).unsqueeze(1).\
                                repeat(1, ncol, 1).view(nrow * ncol, self.noise_dim).to(self.device)
                enc_styles = torch.cat([noises, enc_styles], dim=-1)

                gen_imgs = self.models.G(enc_styles, fake_lbs, fake_lb_lens, local)
                gen_imgs = (1 - gen_imgs).squeeze().cpu().numpy() * 127
                real_imgs = (1 - real_imgs).squeeze().cpu().numpy() * 127
                plt.figure()
                for i in range(nrow):
                    plt.subplot(nrow, 1 + ncol, i * (1 + ncol) + 1)
                    plt.imshow(real_imgs[i], cmap='gray')
                    plt.axis('off')
                    for j in range(ncol):
                        plt.subplot(nrow, 1 + ncol, i * (1 + ncol) + 2 + j)
                        plt.imshow(gen_imgs[i * ncol + j], cmap='gray')
                        plt.axis('off')
                plt.tight_layout()
                plt.show()

    def eval_rand(self):
        self.set_mode('eval')

        with torch.no_grad():
            nrow, ncol = self.opt.test.nrow, 2
            rand_z = prepare_z_dist(nrow, self.opt.GenModel.style_dim, self.device)
            while True:
                text = input('input text: ')
                if len(text) == 0:
                    break

                texts = text.split(' ')
                ncol = len(texts)
                if len(texts) == 1:
                    fake_lbs = self.label_converter.encode(texts)
                    fake_lbs = torch.LongTensor(fake_lbs)
                    fake_lb_lens = torch.IntTensor([len(texts[0])])
                else:
                    fake_lbs, fake_lb_lens = self.label_converter.encode(texts)

                fake_lbs = fake_lbs.repeat(nrow, 1).to(self.device)
                fake_lb_lens = fake_lb_lens.repeat(nrow, ).to(self.device)

                rand_z.sample_()
                rand_styles = rand_z.unsqueeze(1).repeat(1, ncol, 1).view(nrow * ncol, self.opt.GenModel.style_dim)
                gen_imgs = self.models.G(rand_styles, fake_lbs, fake_lb_lens)
                gen_imgs = (1 - gen_imgs).squeeze().cpu().numpy() * 127
                plt.figure()
                for i in range(nrow):
                    for j in range(ncol):
                        plt.subplot(nrow, ncol, i * ncol + 1 + j)
                        plt.imshow(gen_imgs[i * ncol + j], cmap='gray')
                        plt.axis('off')
                plt.tight_layout()
                plt.show()

    def eval_text(self):
        self.set_mode('eval')

        tst_loader = DataLoader(
            get_dataset(self.opt.dataset, self.opt.training.dset_split),
            batch_size=self.opt.test.nrow,
            shuffle=True,
            collate_fn=self.collect_fn
        )

        def get_space_index(text):
            idxs = []
            for i, ch in enumerate(text):
                if ch == ' ':
                    idxs.append(i)
            return idxs

        with torch.no_grad():
            nrow = self.opt.test.nrow
            while True:
                text = input('input text: ')
                if len(text) == 0:
                    break

                batch = next(iter(tst_loader))
                imgs, img_lens, lbs, lb_lens, wids = batch
                real_imgs, real_img_lens = imgs.to(self.device), img_lens.to(self.device)
                fake_lbs = self.label_converter.encode(text)
                fake_lbs = torch.LongTensor(fake_lbs)
                fake_lb_lens = torch.IntTensor([len(text)])

                fake_lbs = fake_lbs.repeat(nrow, 1).to(self.device)
                fake_lb_lens = fake_lb_lens.repeat(nrow,).to(self.device)
                enc_styles, local = self.encode_reference(real_imgs, real_img_lens)
                noises = torch.randn((nrow, self.noise_dim)).to(self.device)
                enc_styles = torch.cat([noises, enc_styles], dim=-1)

                real_imgs = (1 - real_imgs).squeeze().cpu().numpy() * 127
                gen_imgs = self.models.G(enc_styles, fake_lbs, fake_lb_lens, local)
                gen_imgs = (1 - gen_imgs).squeeze().cpu().numpy() * 127
                space_indexs = get_space_index(text)
                for idx in space_indexs:
                    gen_imgs[:, :, idx * 16: (idx + 1) * 16] = 255

                plt.figure()

                for i in range(nrow):
                    plt.subplot(nrow * 2, 1, i * 2 + 1)
                    plt.imshow(real_imgs[i], cmap='gray')
                    plt.axis('off')
                    plt.subplot(nrow * 2, 1, i * 2 + 2)
                    plt.imshow(gen_imgs[i], cmap='gray')
                    plt.axis('off')
                plt.tight_layout()
                plt.show()
