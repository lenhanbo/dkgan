# DKGAN trên IAM

Project này bắt đầu từ [HiGAN gốc](https://github.com/ganji15/HiGAN/tree/1d20891605ca6927459734821dd4adb7f417d166). Nhánh `experiment/gslw` chứa cả DKGAN và HiGAN để train đối chứng trên cùng pipeline. Dùng lệnh dưới đây từ thư mục gốc của project. Các hướng dẫn cũ phía dưới README dành cho phiên bản HiGAN trước khi tích hợp.

## Chạy trên Kaggle

Import [DKGAN_Kaggle.ipynb](notebooks/DKGAN_Kaggle.ipynb), bật GPU và Internet rồi chạy các cell theo thứ tự. Notebook ưu tiên lấy code từ nhánh `experiment/gslw` của [lenhanbo/dkgan](https://github.com/lenhanbo/dkgan). Bản notebook phân phối riêng có thêm bản vá dự phòng để chạy từ HiGAN gốc khi không tải được nhánh. Kiểm tra dòng in nguồn và commit trước khi train.

- Giữ `MODE = "train"`, `MODEL = "dkgan"` cho lần đầu. Muốn train đối chứng, đổi `MODEL = "higan"` và chọn tên lần chạy mới. Mặc định 20 epoch, batch train 16, batch eval 8, Adam 0.0002, 4 lượt D cho mỗi lượt G.
- Để trống `DATA_DIR` cho phép tải dữ liệu từ Hugging Face. Nếu đã gắn Kaggle Dataset, điền thư mục chứa cả hai file HDF5. Chương trình kiểm tra SHA-256, số ảnh, số writer và bảng ký tự.
- Lưu output Kaggle sau mỗi phiên để dùng tiếp. Chọn `MODE = "resume"`, đặt `CHECKPOINT` trỏ tới `resume.pth` từ output cũ, đặt `EPOCHS` bằng tổng số epoch mong muốn. Ví dụ đã xong 8 epoch, đặt 20 để train thêm 12. Resume từ cuối epoch đã lưu gần nhất.
- Với `MODE = "eval"`, dùng `last.pth` trong Kaggle Input hoặc điền `HF_REPO`, `HF_FILE`, `HF_TYPE`. Chọn đúng kiến trúc và số token khi nạp. Checkpoint DSConv không tương thích.
- Đặt `EPOCH_EVAL_SAMPLES` để chọn số ảnh đánh giá giữa các epoch. Mặc định dùng cố định 4.096 ảnh test. Epoch cuối chạy đủ 25.766 ảnh IAM, kể cả khi chỉ train một epoch. Giữ `EVAL_AFTER_TRAIN = False` để không chạy thêm đánh giá có ảnh.

## Chạy bằng dòng lệnh

```bash
python -m pip install -r requirements.txt
python scripts/download_spisgan.py --output-dir data/spisgan
python -m unittest discover -s tests -v
python train.py --data-root data/spisgan --output runs/dkgan
python train.py --config configs/higan_spisgan.yml --data-root data/spisgan --output runs/higan
```

Mỗi epoch tính FID/KID trên toàn bộ tập test. Sau khi lưu `last.pth` và `resume.pth` ở epoch cuối, chương trình nạp `best.pth` (KID thấp nhất) và xuất `imgs/best_test.zip`. ZIP chứa một PNG cho mỗi mẫu test trong `generated/`, bảng `manifest.csv` và điểm của epoch được chọn trong `metrics.json`. Ảnh trong ZIP này dùng chính nội dung của reference. Lượt inference riêng dùng hai từ khác nhau cùng writer, xuất ba cột Reference, Ground truth, Generated trong `imgs/best_comparisons.zip` kèm `pairs.csv`. Trang đầu được lưu ở `imgs/final_generated.png`. `valid.num_previews` đặt số hàng mỗi trang (0 tắt so sánh). Đặt `valid.full_comparisons: false` để chỉ tạo trang đầu. Khi resume, giữ `best.pth` cùng thư mục với `resume.pth`. Chế độ `--max-steps` tắt đánh giá và xuất ảnh.

Sau mỗi lần đánh giá, `eval_history.csv` trong thư mục chạy lưu epoch, phạm vi (`full`), số ảnh, seed, FID, KID (×100) và KID_raw. `resume.pth` mang theo lịch sử này khi đổi phiên Kaggle. Checkpoint cũ chưa có lịch sử chỉ ghi từ epoch tiếp theo.

`last.pth` chứa điểm của epoch vừa xong. `best.pth` chọn KID thấp nhất trên toàn bộ tập test cùng seed và số mẫu, kể cả epoch cuối. Khi resume, các điểm subset cũ vẫn nằm trong lịch sử nhưng không tham gia chọn best.

```bash
python train.py --data-root data/spisgan --resume runs/dkgan/ckpts/resume.pth --epochs 25 --output runs/continued
python eval_preview.py --data-root data/spisgan --ckpt runs/dkgan/ckpts/last.pth --mode both --output runs/eval
python eval_preview.py --data-root data/spisgan --ckpt runs/dkgan/ckpts/last.pth --baseline-ckpt runs/higan/ckpts/last.pth --mode cross --preview-only --output runs/comparison
python eval_preview.py --data-root data/spisgan --ckpt runs/dkgan/ckpts/last.pth --mode cross --local-off --output runs/ablation
python infer.py --reference reference.png --text "writing" --ckpt runs/dkgan/ckpts/last.pth --output runs/word.png
```

`infer.py` nhận một ảnh chữ tối trên nền sáng, đổi chiều cao về 32 px và giữ tỉ lệ. Text giới hạn trong alphabet IAM. Tập train là ảnh từ đơn, nên thử từ đơn trước.

## Nhánh local

- Feature từ CNN dùng chung với writer có kích thước `B × 256 × 3 × W'`. Self-attention bỏ qua cột padding. Mỗi vị trí chia trọng số qua softmax trên K query. Mỗi token lấy trung bình có trọng số của các vị trí. Self-attention thứ hai trộn thông tin giữa token với hệ số học được.
- Trong [configs.yml](configs/configs.yml), `EncModel.local_tokens` mặc định là 12. Kết quả `B × 12 × 256` được chia theo chiều channel thành 128, 64, 64 cho ba GBlock. Nhánh local thêm 877.188 tham số ở K = 12. Vector global của HiGAN vẫn có 96 chiều, ghép với 32 chiều noise.
- Mỗi GBlock sinh K bộ kernel depthwise 3 × 3, một kernel cho mỗi channel. Router tính trọng số từng vị trí từ feature nội dung sau conv1 và token. Gọi z là đầu ra ReLU sau cBN2. Conv2 gốc nhận `z + scale × Σᵢ routerᵢ × DWConvᵢ(z)`. Scale khởi tạo 0,01. Nhánh random style dùng latent 128 chiều và bỏ qua local. Giữ loss adversarial, CTC, writer, tái tạo latent và KL.
- [higan_spisgan.yml](configs/higan_spisgan.yml) tắt cả encoder local lẫn modulation để train baseline độc lập. Local OFF chỉ tắt đường local của chính checkpoint DKGAN khi suy luận.

## Cách đọc kết quả

Dữ liệu [SpiS-GAN](https://huggingface.co/DAIR-Group/SpiS-GAN) gồm 66.603 ảnh train của 339 writer và 25.766 ảnh test của 161 writer. Preview trong quá trình học dùng tập train. Đánh giá cuối dùng tập test, cùng seed và cùng thứ tự target cho các checkpoint được so sánh.

| Chế độ | Cách chọn reference | Mục đích |
| --- | --- | --- |
| replication | Dùng chính ảnh target | Đo khả năng tái tạo |
| cross | Cùng writer, khác nội dung. Nếu từ đích trùng từ tham chiếu chính, dùng ảnh thay thế cùng writer | Đo khả năng chuyển style one-shot |

Trong từng thư mục, `pairs.csv` ghi cặp ảnh, `preview.png` giữ nguyên bề rộng, `metrics.json` ghi số mẫu, FID và cả hai thang KID. Phần [tiền xử lý SpiS-GAN](https://github.com/DAIR-Group/SpiS-GAN/blob/main/fid_kid/fid_kid.py) đổi đuôi padding toàn −1 thành trắng, chuẩn hóa về [0, 1], lặp ba kênh rồi pad trắng bên phải hoặc cắt bên phải ở 4H = 128 px. Cả ảnh thật và sinh đều qua bước này. Inception có 2.048 chiều. `KID = 100 × KID_raw`. Cần giữ nguyên cách ghép cặp, seed, batch và tiền xử lý khi so điểm. Dùng `--limit` để chạy thử trên tập con.

Với DKGAN, `maps.npz` lưu assignment và routing của ba block cho mẫu preview đầu. `diagnostics.json` ghi cosine giữa các token, giữa các kernel và tỉ lệ chuẩn residual so với z. Nếu cosine luôn gần 1 hoặc các map trùng nhau, cần kiểm tra liệu các token có đang học cùng một đặc trưng. Competitive attention không đảm bảo mỗi token tự chuyên biệt hóa theo một loại nét.
