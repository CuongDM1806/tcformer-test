# Kịch bản nói theo từng slide: SSM-DAN

Tổng thời lượng khoảng 28 phút. Số liệu là trung bình 3 seed, tính theo từng người trước rồi mới lấy trung bình.

---

## Slide 1. Trang bìa (30 giây)

Em xin chào thầy cô. Bài toán em làm là đọc tín hiệu điện não EEG để đoán người dùng đang tưởng tượng cử động tay trái, tay phải, hai chân hay lưỡi, trong khi họ không hề cử động thật. Đoán đúng thì có thể dùng tín hiệu đó để điều khiển thiết bị hoặc hỗ trợ tập phục hồi chức năng.

Khó ở chỗ tín hiệu này yếu và khác nhau giữa người này với người kia, nên một mô hình học trên những người cũ thường đoán kém khi gặp người mới. Câu hỏi của em là: với một người mới, có đoán được mà không cần họ ghi trước dữ liệu có nhãn hay không.

---

## Slide 2. Quá trình phát triển (1 phút 30)

Hàng trên là các bộ giải mã. Ban đầu CSP và FBCSP dùng đặc trưng thiết kế tay. Từ 2017, ShallowConvNet và DeepConvNet học trực tiếp từ EEG thô, rồi EEGNet thu gọn mạng tích chập. Gần đây Conformer, ATCNet và TCFormer thêm attention, đổi lại chi phí tăng theo bình phương độ dài chuỗi. Mamba và MI-Mamba đưa mô hình không gian trạng thái vào với chi phí tuyến tính.

Điểm chung của hàng này là mô hình học trên những người cũ rồi dùng nguyên cho người mới.

Hàng dưới là hướng thích ứng miền, dùng EEG không nhãn của người mới. DAN đưa MMD vào mạng sâu để kéo phân bố đặc trưng nguồn và đích lại gần nhau. DANN thêm một bộ phân biệt miền và huấn luyện đối kháng. Riêng cho BCI, T-TIME thích ứng từng trial lúc kiểm thử, RMETNet dùng MMD khi huấn luyện cho MI liên chủ thể, còn BFT thích ứng lúc kiểm thử mà không cần lan truyền ngược.

SSM-DAN nối hai hàng này: backbone đi theo hàng trên, phần thích ứng dùng các ý tưởng của hàng dưới.

---

## Slide 3. Khoảng trống nghiên cứu (2 phút)

Khoảng trống thứ nhất là người dùng mới không có nhãn. Tín hiệu của hai người khác nhau ngay từ giải phẫu đầu và vị trí điện cực, nên mô hình học trên người khác giảm độ chính xác rõ khi gặp người mới. Cách khắc phục thường là bắt người đó ghi thêm một buổi hiệu chuẩn có nhãn gồm hàng trăm lần thử, vừa tốn kém vừa gây mệt. Đã có những cách chỉ dùng EEG không nhãn như RMETNet, T-TIME và BFT, nhưng độ chính xác trên người mới vẫn chưa cao.

Khoảng trống thứ hai là khác biệt giữa các buổi đo. Tín hiệu của cùng một người cũng thay đổi theo ngày, vì điện cực được gắn lại và trạng thái người dùng khác đi. Các nghiên cứu hiện nay chủ yếu xử lý khác biệt giữa người với người, còn căn chỉnh thường làm một lần rồi giữ nguyên, nên chưa rõ nó còn đúng ở buổi sau hay không.

Khoảng trống thứ ba là con số chưa sát thực tế. Nhiều kết quả được đo khi huấn luyện và kiểm thử cùng buổi, khi gộp dữ liệu người được kiểm thử vào huấn luyện, hoặc chỉ làm bài toán hai lớp. Các con số này khó so với nhau và thường lạc quan hơn những gì người dùng mới thực sự nhận được.

Em bắt đầu từ khoảng trống thứ ba, tức là giao thức đánh giá.

**Ghi chú:**

- Không nói các thành phần là mới: RA, AutoDIAL, MMD, đối kháng, InfoMax, Tent đều đã có. Đóng góp là quy trình ghép chúng theo thứ tự dữ liệu xuất hiện, giao thức đánh giá và các phân tích.
- Không nói “chưa ai xử lý khác biệt giữa các buổi”: T-TIME, BFT và RA gốc đều đã xử lý. Cái mới là phân tích khi nào tham chiếu cố định hỏng.

---

## Slide 4. Khoảng trống 3: số công bố được đo thế nào (1 phút 30)

Để làm rõ khoảng trống thứ ba, em đọc lại phần đánh giá trong bài gốc của từng phương pháp so sánh.

Hàng xanh là benchmark của TCFormer, có Conformer, ATCNet và TCFormer. Giao thức của họ rõ ràng và gần với bài: người nguồn học trên buổi 1, người đích được thử trên buổi 2, lấy epoch cuối, chạy 5 seed. Vì vậy em dùng hàng này để kiểm tra việc chạy lại.

Các hàng cam là những chỗ khác hoặc chưa rõ. EEGEncoder công bố 74.48% và gọi là subject independent, nhưng thực chất gộp tập huấn luyện và tập kiểm thử của cả chín người, nên người được thử đã có mặt khi huấn luyện. SATrans-Net và RMETNet có làm LOSO nhưng không nêu dùng buổi nào, chọn mô hình theo đâu hay chạy mấy lần; riêng RMETNet đưa dữ liệu đích vào nhánh Riemann và MMD, nên không rõ những trial đó có trùng với trial được chấm hay không.

T-TIME và BFT chỉ làm bài toán hai lớp tay trái, tay phải, và chỉ dùng buổi 1, nên không có khác biệt giữa các ngày. Con số 79.30% của T-TIME là kết hợp năm mô hình; một mô hình đạt 76.44%. Ở BFT, số nhánh K được chọn theo độ chính xác đo trong chính giao thức đánh giá.

Đây không phải lỗi của các bài đó, mà là mỗi bài trả lời một câu hỏi khác. Nhưng vì vậy các con số không so trực tiếp được với nhau, và em chạy lại mọi phương pháp trong cùng một giao thức.

**Ghi chú:**

- Nói “chưa nêu rõ”, không nói “sai” hay “gian lận”.
- T-TIME và BFT dùng BNCI2014001 của MOABB, chính là BCI IV-2a, nhưng chỉ lấy hai lớp.
- Nguồn: toàn văn TCFormer, EEGEncoder, SATrans-Net trên PMC; RMETNet trên PLOS ONE; T-TIME arXiv 2412.07228; BFT arXiv 2601.07556.

---

## Slide 5. Giao thức LOSO theo thời gian (1 phút 30)

Mỗi lượt, em để riêng một người làm đích, những người còn lại là nguồn có nhãn.

Với người nguồn, buổi 1 dùng để huấn luyện, buổi 2 làm tập validation để chọn checkpoint. Như vậy việc chọn mô hình không đụng đến nhãn của người đích.

Với người đích, không nhãn nào được dùng. Buổi 1 tham gia Giai đoạn 1 dưới dạng dữ liệu không nhãn. Buổi 2 đóng vai ngày sử dụng: mô hình tinh chỉnh BatchNorm bằng IM-TTA, rồi dự đoán. Nhãn buổi 2 chỉ dùng để chấm điểm.

Giao thức này mô phỏng tình huống triển khai: người mới đến, không có nhãn, và được giải mã vào một ngày khác với ngày dữ liệu cũ được ghi. Nếu dùng nhãn đích ở bất kỳ bước nào, kể cả chỉ để chọn checkpoint, kết quả sẽ lạc quan hơn thực tế. Mọi phương pháp so sánh đều được em chạy lại trong cùng giao thức này.

**Ghi chú:**

- BCI IV-2b chia buổi 1–3 / 4–5, Zhou2016 chia buổi 1–2 / 3.
- Siêu tham số giống nhau ở mọi fold, trọng số loss không tinh chỉnh trên nhãn đích.

---

## Slide 6. Kiến trúc SSM-DAN (1 phút 30)

Mô hình có hai phần. Phần (a) là backbone. Em không thiết kế từ đầu mà lấy TCFormer, giữ nguyên tích chập đa thang và TCN, chỉ thay Transformer bằng khối SSM chọn lọc hai chiều. Các tham số của SSM phụ thuộc vào đầu vào, nên ở mỗi bước mô hình tự quyết định giữ bao nhiêu thông tin, và chi phí tăng tuyến tính theo độ dài chuỗi.

Vì chỉ khác ở bộ mã hóa thời gian, so sánh với TCFormer khá trực tiếp. Khi chỉ học trên người nguồn, SSM-DAN đạt 62.69% trên BCI IV-2a, TCFormer đạt 61.15%, với số tham số 98.4K so với 127.2K.

Phần (b) là adaptation head gồm AutoDIAL, residual aligner và bộ phân loại. Nhánh đối kháng màu đỏ chỉ dùng khi huấn luyện. Màu xanh lá đánh dấu các lớp BatchNorm mà IM-TTA sẽ cập nhật.

Lúc dự đoán, một trial đi qua backbone, nhánh đích của AutoDIAL, residual aligner rồi bộ phân loại.

**Ghi chú:**

- MI-Mamba đã có, không nói “chưa ai dùng Mamba cho EEG”.

---

## Slide 7. Hai giai đoạn (1 phút 30)

Mỗi thành phần được đặt vào đúng lúc dữ liệu của nó có sẵn trong thực tế.

Giai đoạn 1 diễn ra khi huấn luyện, dùng dữ liệu nguồn có nhãn và các buổi trước không nhãn của người đích. Ở mức tín hiệu, Riemannian alignment làm trắng mỗi trial bằng trung bình hiệp phương sai của chính người đó. Ở mức đặc trưng, AutoDIAL học mức trộn thống kê nguồn và đích trong lớp chuẩn hóa, còn MMD và huấn luyện đối kháng kéo phân bố đặc trưng hai miền lại gần nhau.

Giai đoạn 2 diễn ra vào ngày sử dụng, khi chỉ có tín hiệu không nhãn của buổi đó. IM-TTA tối thiểu hóa loss InfoMax và chỉ cập nhật gamma, beta của BatchNorm trong backbone, sau đó ước lượng lại thống kê đích của AutoDIAL. Có hai chế độ: offline chạy 5 bước Adam trên cả buổi, online cập nhật sau mỗi trial với cửa sổ 8 trial và không dùng tín hiệu tương lai.

**Ghi chú:**

- Thành phần đa dạng trong InfoMax ngăn mọi dự đoán dồn về một lớp.

---

## Slide 8. Công thức: khối SSM chọn lọc (1 phút)

Đây là phép quét bên trong mỗi khối SSM, thay cho attention của Transformer. Ở mỗi bước thời gian t, trạng thái ẩn h_t bằng trạng thái cũ nhân với hệ số suy giảm exp(Δ_t A), cộng với đầu vào mới u_t nhân với Δ_t B_t. Đầu ra z_t đọc trạng thái qua C_t, cộng thêm đường tắt d nhân u_t.

Chữ "chọn lọc" nằm ở dòng thứ ba: Δ_t, B_t và C_t được tính từ chính u_t. Khi Δ_t lớn, mô hình nhận nhiều thông tin mới; khi Δ_t nhỏ, nó giữ trạng thái cũ. Nhờ vậy mô hình tự chọn đoạn nào trong trial là quan trọng, ví dụ đoạn có ERD/ERS. A được tham số hóa âm để trạng thái luôn suy giảm, phép quét không bị nổ. Năm khối xen kẽ quét xuôi và quét ngược.

**Ghi chú:**

- Chi phí tuyến tính theo độ dài trial, khác với attention tăng theo bình phương.

**Cách đọc công thức:**

| Công thức | Đọc là |
|---|---|
| `h_t = \exp(\Delta_t A)\odot h_{t-1} + \Delta_t B_t\odot u_t` | h t bằng e mũ (delta t nhân A), nhân từng phần tử với h t trừ 1, cộng delta t nhân B t, nhân từng phần tử với u t. |
| `z_t = C_t^{\top} h_t + d\odot u_t` | z t bằng C t chuyển vị nhân h t, cộng d nhân từng phần tử với u t. |
| `[\Delta_t,B_t,C_t]=W_x u_t,\quad \Delta_t=\min(\mathrm{softplus}(\cdot),1)` | delta t, B t, C t bằng W x nhân u t; delta t bằng min của softplus và 1. |
| `A=-\exp(A_{\log})` | A bằng trừ e mũ A log. |

**Kí hiệu:** ⊙: nhân từng phần tử. Δ: delta, bước thời gian học được. u_t: đầu vào ở bước t. h_t: trạng thái ẩn. ᵀ: chuyển vị. W_x: ma trận chiếu học được. softplus: hàm làm trơn, luôn dương.

---

## Slide 9. Công thức: căn chỉnh Riemann (RA) (1 phút 30)

RA là bước căn chỉnh ở mức tín hiệu, làm trước khi đưa EEG vào mạng. Với mỗi trial X_i, em tính hiệp phương sai Σ_i giữa các kênh, ước lượng bằng OAS để ma trận ổn định. Hiệp phương sai này phản ánh giải phẫu đầu và vị trí điện cực, nên khác nhau giữa người với người.

Tiếp theo là tìm mức nền của mỗi người. R là ẩn cần tìm, giống x khi tìm cực tiểu một hàm; mỗi giá trị thử của R là một mốc; d đo một trial lệch khỏi mốc đó bao nhiêu, tính theo tỉ lệ, nên mạnh gấp đôi hay yếu đi một nửa đều lệch như nhau, và d bằng 0 khi trial trùng mốc. R̄ là mốc có tổng độ lệch đến mọi trial nhỏ nhất, gọi là tâm Riemann. Ví dụ một người có hai trial với độ mạnh 8 và 2 thì R̄ bằng 4, vì 8 gấp đôi 4 và 2 bằng nửa 4; còn trung bình cộng 5 thì không cân. R̄ tính riêng cho từng người, từ mọi trial buổi 1, không cần nhãn. Cuối cùng, mỗi trial được nhân với R̄ mũ trừ một phần hai. Sau phép làm trắng này, tâm hiệp phương sai của mọi người đều về ma trận đơn vị, tức là mọi người được đặt về cùng một gốc.

Bảng dưới cho thấy cách áp dụng theo buổi. Mỗi người có R̄ riêng, luôn tính từ buổi 1. Với người nguồn, R̄ buổi 1 làm trắng cả buổi 1 dùng để train và buổi 2 dùng làm validation. Với người đích, R̄ tính từ các trial không nhãn của buổi 1, rồi dùng lại để làm trắng buổi 2 trước IM-TTA. Như vậy buổi đánh giá không tham gia vào việc tính tham chiếu.

Biến thể theo buổi ở Hình 5 thì tính một R̄ mới từ chính buổi 2. Biến thể này cần cả buổi nên chỉ chạy offline.

**Ghi chú:**

- RA không có tham số học và không dùng nhãn.
- Cập nhật tham chiếu theo buổi là ý của RA gốc (Zanini 2018); bài chỉ phân tích khi nào nó cần thiết.

**Cách đọc công thức:**

| Công thức | Đọc là |
|---|---|
| `\Sigma_i=\mathrm{OAS}(X_i)\in\mathbb{R}^{C\times C}` | Sigma i bằng OAS của X i, là ma trận C nhân C. |
| `d(R,\Sigma_i)=\left\Vert \log\left(R^{-1/2}\Sigma_i R^{-1/2}\right)\right\Vert _F` | d của R và Sigma i bằng chuẩn Frobenius của log của (R mũ trừ một phần hai, nhân Sigma i, nhân R mũ trừ một phần hai). |
| `\bar{R}=\mathrm{arg\,min}_{R}\sum_{i}d^2(R,\Sigma_i)` | R gạch là ma trận R làm nhỏ nhất tổng theo i của d bình phương của R và Sigma i. |
| `\widetilde{X}_i=\bar{R}^{-1/2}X_i` | X ngã i bằng R gạch mũ trừ một phần hai, nhân X i. |

**Kí hiệu:** X_i: trial i, C kênh × T mẫu. Σ_i: hiệp phương sai của trial i (khác dấu tổng Σ có chỉ số dưới). OAS: ước lượng co rút Oracle Approximating Shrinkage. R: ẩn cần tìm (ma trận C×C), mỗi giá trị thử là một mốc. d(R, Σ_i): độ lệch của Σ_i so với mốc R. R̄: tâm Riemann, mốc có tổng độ lệch nhỏ nhất. ‖·‖_F: chuẩn Frobenius. I: ma trận đơn vị.

---

## Slide 10. Công thức: AutoDIAL (1 phút 30)

Dòng đầu là đầu vào của AutoDIAL. f là vector đặc trưng 64 chiều của một trial, lấy từ đầu ra TCN: trung bình của bước thời gian cuối h_L và trung bình theo thời gian của mọi h_t. 64 chiều gồm 4 nhóm, mỗi nhóm 16: ba nhóm từ ba thang tích chập và một nhóm từ nhánh SSM. Trong bài viết, vector này ký hiệu là q; trên hình kiến trúc là f.

Trial nguồn được chuẩn hóa bằng trung bình và phương sai của nguồn. Trial đích được chuẩn hóa bằng thống kê trộn mu alpha, sigma alpha. γ và β dùng chung cho hai miền.

α quyết định mức trộn. α bằng 0 thì đích dùng thống kê nguồn, chênh lệch giữ nguyên. α bằng 1 thì đích tự chuẩn hóa, chênh lệch trung bình và phương sai bị xóa. AutoDIAL học α trong khoảng giữa, riêng cho từng nhóm trong 4 nhóm, khởi tạo 0.5. Phương sai trộn có thêm số hạng α(1−α)(μ_t−μ_s)² vì đây là phương sai của hỗn hợp hai phân bố.

Đầu ra f mũ đi tiếp vào bộ căn chỉnh dư rồi vào bộ phân loại.

**Ghi chú:**

- α chỉ học từ entropy chéo nguồn và InfoMax đích; các hàm căn chỉnh không đẩy α, nếu không α sẽ luôn tiến về 1.
- Lưu ý ký hiệu: bài viết dùng q, hình 1 dùng f.

**Cách đọc công thức:**

| Công thức | Đọc là |
|---|---|
| `f=\tfrac{1}{2}\left(h_L+\tfrac{1}{L}\sum_{t=1}^{L}h_t\right)\in\mathbb{R}^{64}` | f bằng một phần hai nhân (h L cộng một chia L nhân tổng t từ 1 đến L của h t), là vector 64 chiều. |
| `\hat{f}^{s}=\gamma\odot\frac{f^{s}-\mu_s}{\sqrt{\sigma_s^2+\epsilon}}+\beta` | f mũ s bằng gamma nhân từng phần tử với (f s trừ muy s) chia căn của (sigma s bình phương cộng epsilon), cộng beta. |
| `\hat{f}^{t}=\gamma\odot\frac{f^{t}-\mu_\alpha}{\sqrt{\sigma_\alpha^2+\epsilon}}+\beta` | f mũ t bằng gamma nhân từng phần tử với (f t trừ muy alpha) chia căn của (sigma alpha bình phương cộng epsilon), cộng beta. |
| `\mu_\alpha=\alpha\mu_t+(1-\alpha)\mu_s` | muy alpha bằng alpha nhân muy t, cộng (một trừ alpha) nhân muy s. |
| `\sigma_\alpha^2=\alpha\sigma_t^2+(1-\alpha)\sigma_s^2+\alpha(1-\alpha)(\mu_t-\mu_s)^2` | sigma alpha bình phương bằng alpha nhân sigma t bình phương, cộng (một trừ alpha) nhân sigma s bình phương, cộng alpha nhân (một trừ alpha) nhân bình phương của (muy t trừ muy s). |

**Kí hiệu:** h_t: đầu ra TCN ở bước t; L: số bước thời gian. Dấu ^ trên f đọc là "mũ" (f đã chuẩn hóa); chữ s, t viết trên là nhãn nguồn, đích, không phải lũy thừa. μ: muy, trung bình. σ²: phương sai. γ, β: gamma, beta. ε: epsilon, số rất nhỏ tránh chia cho 0. α: alpha.

---

## Slide 11. Công thức: MMD và tMMD (1 phút 30)

MMD đo khoảng cách giữa hai tập vector trong một lô, a của nguồn và b của đích. Hai số hạng đầu là mức giống nhau bên trong từng miền, số hạng cuối là mức giống nhau giữa hai miền. Nếu hai phân bố trùng nhau thì MMD bằng 0. Mức giống nhau đo bằng nhân k, là tổng năm nhân Gauss với độ rộng từ một phần tư đến bốn lần khoảng cách trung bình trong lô, nên không phải chọn tay một độ rộng.

MMD và tMMD dùng cùng công thức này, chỉ khác vị trí. MMD đặt ở cuối, trên f phẩy: đặc trưng sau AutoDIAL và bộ căn chỉnh dư, chính là thứ bộ phân loại nhìn thấy. Bộ căn chỉnh dư cộng thêm một hiệu chỉnh nhỏ s nhân g(f mũ), với s học được và khởi tạo 0.1.

tMMD đặt sớm hơn, trên trung bình theo thời gian của đầu ra TCN, trước bước gộp và trước AutoDIAL. Nó nhìn thấy thông tin của mọi bước thời gian và đẩy gradient thẳng vào backbone, nên căn chỉnh cả phần đặc trưng mà bước gộp có thể làm mất. Trọng số của tMMD là 0.1, nhỏ hơn MMD là 0.5, vì đây là hàm phụ.

**Ghi chú:**

- tMMD không có tham số học.

**Cách đọc công thức:**

| Công thức | Đọc là |
|---|---|
| `\mathrm{MMD}^2(a,b)=\frac{\sum_{i\neq j}k(a_i,a_j)}{n_s(n_s-1)}+\frac{\sum_{i\neq j}k(b_i,b_j)}{n_t(n_t-1)}-\frac{2\sum_{i,j}k(a_i,b_j)}{n_s n_t}` | MMD bình phương của a, b bằng tổng theo i khác j của k(a i, a j) chia n s nhân (n s trừ 1); cộng tổng theo i khác j của k(b i, b j) chia n t nhân (n t trừ 1); trừ hai lần tổng theo i, j của k(a i, b j) chia n s nhân n t. |
| `k(a,b)=\sum_{u=0}^{4}\exp\left(-\frac{\Vert a-b\Vert ^2}{\delta\,2^{\,u-2}}\right)` | k của a, b bằng tổng u từ 0 đến 4 của e mũ (trừ bình phương chuẩn của a trừ b, chia delta nhân 2 mũ u trừ 2). |
| `\mathcal{L}_{\mathrm{mmd}}=\mathrm{MMD}^2(f'^{s},f'^{t}),\quad f'=\hat{f}+s\cdot g(\hat{f})` | L mmd bằng MMD bình phương của f phẩy s và f phẩy t; f phẩy bằng f mũ cộng s nhân g của f mũ. |
| `\mathcal{L}_{\mathrm{tmmd}}=\mathrm{MMD}^2(\bar{h}^{s},\bar{h}^{t}),\quad \bar{h}=\tfrac{1}{L}\sum_{t=1}^{L}h_t` | L tmmd bằng MMD bình phương của h gạch s và h gạch t; h gạch bằng một chia L nhân tổng t từ 1 đến L của h t. |

**Kí hiệu:** a, b: tập vector nguồn và đích trong lô. n_s, n_t: số trial nguồn, đích trong lô. k: hàm nhân. δ: delta, khoảng cách bình phương trung bình. f′: đặc trưng sau bộ căn chỉnh dư. g: mạng nhỏ LN–Linear–GELU–Linear–LN. s: hệ số học được. h̄: trung bình theo thời gian của đầu ra TCN.

---

## Slide 12. Công thức: đối kháng và hàm mục tiêu Giai đoạn 1 (1 phút)

Bộ phân biệt miền D là một MLP nhỏ, nhận f phẩy và cho xác suất trial thuộc đích. 𝓛_adv là entropy chéo nhị phân của D. Ground truth ở đây là d_k, nhãn miền của trial k: 0 nếu trial đến từ người nguồn, 1 nếu từ người đích. Nhãn này luôn có sẵn vì ta biết trial lấy từ ai; nhãn cử động của người đích không được dùng.

Với mỗi trial, chỉ một vế còn lại. Trial nguồn có d bằng 0 nên chỉ giữ log của một trừ D, tức xác suất D nói nguồn. Trial đích có d bằng 1 nên chỉ giữ log D. Nói gọn, 𝓛_adv là trung bình của trừ log xác suất D gán cho đáp án đúng. D đoán đúng hết thì 𝓛_adv gần 0; D chỉ đoán năm mươi năm mươi thì 𝓛_adv khoảng ln 2, tức 0.69.

Giữa mạng và D có lớp đảo gradient. Chiều thuận giữ nguyên đặc trưng, chiều ngược nhân gradient với trừ λ. Vì vậy D học phân biệt hai miền, còn mạng phía trước học làm D đoán sai, tức là học đặc trưng không phân biệt được nguồn hay đích. λ tăng dần từ 0 lên 1 để giai đoạn đầu mô hình học phân loại trước.

Dòng cuối là hàm mục tiêu Giai đoạn 1. Entropy chéo trên nguồn là hàm có nhãn duy nhất, giữ trọng số 1. Đối kháng giữ trọng số 1 vì đã được λ điều tiết, MMD 0.5, InfoMax trên buổi trước của đích và tMMD 0.1. Bộ trọng số dùng chung cho mọi bộ dữ liệu và không tinh chỉnh theo nhãn đích.

**Cách đọc công thức:**

| Công thức | Đọc là |
|---|---|
| `D(f')=\mathrm{sigmoid}\left(\mathrm{MLP}_{64\to128\to64\to1}(f')\right)` | D của f phẩy bằng sigmoid của MLP 64 sang 128 sang 64 sang 1 áp lên f phẩy. |
| `\mathcal{L}_{\mathrm{adv}}=-\frac{1}{N}\sum_{k=1}^{N}\Big[d_k\log D(f'_k)+(1-d_k)\log\big(1-D(f'_k)\big)\Big]` | L adv bằng trừ một chia N nhân tổng k từ 1 đến N của [d k nhân log D của f phẩy k, cộng (một trừ d k) nhân log của (một trừ D của f phẩy k)]. |
| `\mathrm{GRL}(f')=f',\quad \frac{\partial\,\mathrm{GRL}}{\partial f'}=-\lambda I,\quad \lambda=\frac{2}{1+e^{-10p}}-1` | GRL của f phẩy bằng f phẩy; đạo hàm GRL theo f phẩy bằng trừ lambda nhân ma trận đơn vị; lambda bằng 2 chia (1 cộng e mũ trừ 10 p), trừ 1. |
| `\mathcal{L}=\mathcal{L}_{\mathrm{cls}}+0.1\,\mathcal{L}_{\mathrm{IM}}^{t}+\mathcal{L}_{\mathrm{adv}}+0.5\,\mathcal{L}_{\mathrm{mmd}}+0.1\,\mathcal{L}_{\mathrm{tmmd}}` | L bằng L cls, cộng 0.1 L IM đích, cộng L adv, cộng 0.5 L mmd, cộng 0.1 L tmmd. |

**Kí hiệu:** D: bộ phân biệt miền. d_k: nhãn miền thật của trial k (nguồn 0, đích 1). N = n_s + n_t: tổng số trial nguồn và đích trong lô. sigmoid: hàm đưa về khoảng (0,1). λ: lambda. p: tiến độ huấn luyện từ 0 đến 1. I: ma trận đơn vị. cls: phân loại.

---

## Slide 13. Công thức: IM-TTA (1 phút 30)

IM-TTA chạy ở Giai đoạn 2, trên chính buổi cần giải mã. Mỗi lớp BatchNorm l trong backbone có hai tham số: γ_l là hệ số co giãn, β_l là độ dời. Khi thích ứng, trung bình μ_𝓑 và phương sai σ²_𝓑 được tính trên dữ liệu đích: cả buổi khi offline, cửa sổ gần nhất khi online.

Tập tham số được cập nhật θ chỉ gồm γ và β của các BatchNorm trong backbone: ở khối tích chập đa thang, các tích chập 1×1 quanh SSM và TCN. Mọi thứ khác giữ nguyên: trọng số tích chập, SSM, AutoDIAL gồm cả α, bộ căn chỉnh và bộ phân loại. Nhờ vậy mô hình không đi quá xa bản đã học.

Hàm được tối thiểu hóa là InfoMax. Số hạng đầu là entropy trung bình của từng dự đoán, càng nhỏ thì mỗi dự đoán càng chắc chắn. Số hạng sau là entropy của dự đoán trung bình, bị trừ đi nên được khuyến khích lớn, tức là các lớp trải đều, không dồn về một lớp.

Cập nhật bằng Adam với tốc độ học 10 mũ trừ 4. Offline lấy cả buổi làm một lô, chạy 5 bước. Online dự đoán trial i bằng cửa sổ 8 trial gần nhất, rồi chạy một bước trên cửa sổ đó cho các trial sau. Cuối cùng, thống kê đích của AutoDIAL được ước lượng lại trên buổi đánh giá, α giữ nguyên.

**Ghi chú:**

- Ở online, cửa sổ lớn dần ở các trial đầu; cập nhật chỉ bắt đầu khi đủ 8 trial.
- Không dùng nhãn đích ở bước nào.

**Cách đọc công thức:**

| Công thức | Đọc là |
|---|---|
| `\mathrm{BN}_l(x)=\gamma_l\odot\frac{x-\mu_{\mathcal{B}}}{\sqrt{\sigma^2_{\mathcal{B}}+\epsilon}}+\beta_l` | BN l của x bằng gamma l nhân từng phần tử với (x trừ muy B) chia căn của (sigma B bình phương cộng epsilon), cộng beta l. |
| `\theta=\{\gamma_l,\beta_l\}_{l\in\mathrm{backbone}}` | theta là tập gamma l, beta l của mọi lớp BatchNorm l trong backbone. |
| `\mathcal{L}_{\mathrm{IM}}=\frac{1}{N}\sum_{j=1}^{N}H(p_j)-H(\bar{p}),\quad H(p)=-\sum_k p_k\log p_k` | L IM bằng một chia N nhân tổng j từ 1 đến N của H của p j, trừ H của p gạch; H của p bằng trừ tổng theo k của p k nhân log p k. |
| `\theta\leftarrow\theta-\mathrm{Adam}_{\eta}(\nabla_\theta\,\mathcal{L}_{\mathrm{IM}}),\quad \eta=10^{-4}` | theta được gán bằng theta trừ bước Adam với tốc độ học eta theo gradient của L IM đối với theta; eta bằng 10 mũ trừ 4. |
| `\mu_t,\ \sigma_t^2\leftarrow\text{thống kê của }f\text{ trên buổi đánh giá}` | muy t, sigma t bình phương được gán bằng thống kê của f trên buổi đánh giá. |

**Kí hiệu:** BN_l: lớp BatchNorm thứ l. γ_l: hệ số co giãn. β_l: độ dời. 𝓑: lô hoặc cửa sổ dữ liệu đích. θ: theta, tập tham số được cập nhật. H: entropy. p_j: xác suất các lớp của trial j. p̄: dự đoán trung bình. ∇: gradient. η: eta, tốc độ học. ←: phép gán.

---

## Slide 14. Bốn bộ dữ liệu (45 giây)

Em dùng bốn bộ dữ liệu. BCI IV-2a có 9 người, 22 kênh, 4 lớp, là bài toán khó và phổ biến nhất. BCI IV-2b cũng 9 người nhưng chỉ 3 kênh, để xem phương pháp còn có ích khi có rất ít điện cực. Zhou2016 có 4 người với các buổi cách nhau xa. OpenBMI có 54 người và chỉ dùng cho ablation, để kiểm tra các kết luận trên một tập lớn hơn.

**Ghi chú:**

- Mọi con số là trung bình 3 seed, tính theo từng người trước rồi mới lấy trung bình.

---

## Slide 15. Kết quả BCI IV-2a (1 phút 30)

Các phương pháp được xếp theo nhóm, theo lượng dữ liệu đích mà chúng được phép dùng, và mỗi nhóm được so với biến thể SSM-DAN có cùng quyền đó.

Mô hình đầy đủ đạt 75.66% offline, tăng khoảng 13 điểm so với khi chỉ học trên nguồn, và vượt mọi mô hình chỉ dùng nguồn trên cả 9 người. Trong nhóm UDA, Giai đoạn 1 của SSM-DAN vượt RMETNet trên cả 9 người. Trong nhóm thích ứng online, SSM-DAN cho độ chính xác cao nhất; so với BFT, nó hơn trên 7 trong 9 người nhưng sau hiệu chỉnh Holm chưa đạt ý nghĩa thống kê.

Khi chạy online từng trial, mô hình đầy đủ đạt 73.23%, vẫn hơn baseline mạnh nhất khoảng 7 điểm. Ưu thế này vì vậy không phụ thuộc vào việc thấy trước cả buổi đánh giá.

**Ghi chú:**

- Source-only 62.69 → đầy đủ 75.66, κ 0.675. p_Holm = 0.027 so với nhóm source-only.
- So với BFT: p = 0.055 sau Holm. Nói “cao hơn”, không nói “cao hơn có ý nghĩa”.

---

## Slide 16. Kết quả BCI IV-2b (45 giây)

BCI IV-2b chỉ có 3 kênh và dịch chuyển giữa các buổi nhỏ, nên các phương pháp cho kết quả sát nhau. SSM-DAN vẫn cao nhất với 84.35% offline và 83.69% online. Trong nhóm thích ứng online, SSM-DAN vượt BFT có ý nghĩa thống kê trên cả 9 người.

**Ghi chú:**

- Baseline mạnh nhất: BFT 81.19, TCFormer 81.16.

---

## Slide 17. Kết quả Zhou2016 (1 phút)

Trên Zhou2016, T-TIME đạt cao nhất với 85.00%. SSM-DAN offline đạt 83.94%, kém khoảng 1 điểm, online đạt 82.78%.

Bộ này chỉ có 4 người và 14 kênh, nên có ít người nguồn để học và ít kênh để căn chỉnh không gian. Trong điều kiện đó, các phương pháp thích ứng trên buổi đánh giá cho kết quả gần nhau. Với 4 người, p nhỏ nhất của kiểm định Wilcoxon chính xác là 0.125, nên không khác biệt nào trên bộ này có thể đạt ý nghĩa thống kê.

**Ghi chú:**

- Tự nói ra điểm yếu này trước khi bị hỏi.

---

## Slide 18. Số công bố và số chạy lại (1 phút)

Bảng này đặt số công bố trong bài gốc cạnh số em chạy lại. Trên 2a, số chạy lại thường thấp hơn, vì giao thức gốc dễ hơn: T-TIME và BFT công bố trên bài toán hai lớp, EEGEncoder gộp dữ liệu của người được kiểm thử vào huấn luyện.

Ở những chỗ giao thức gốc tương tự, như benchmark của TCFormer, hai con số chênh trong khoảng 3 điểm. Điều đó cho thấy việc chạy lại là đáng tin, và khoảng chênh còn lại đến từ giao thức.

Ba ô dưới bảng tóm tắt lại: benchmark TCFormer cùng cách chia buổi; EEGEncoder gộp dữ liệu người được thử, T-TIME và BFT chỉ hai lớp và chỉ buổi 1, T-TIME 79.30 là kết hợp năm mô hình; SATrans-Net và RMETNet chưa nêu rõ buổi dùng, cách chọn mô hình và số lần chạy.

**Ghi chú:**

- RMETNet công bố 71.39%, chạy lại 57.97%.

---

## Slide 19. Ma trận nhầm lẫn (45 giây)

IM-TTA dùng loss entropy, nên có nguy cơ dồn mọi dự đoán về vài lớp. Em kiểm tra bằng ma trận nhầm lẫn trung bình 3 seed. Macro-F1 bám sát độ chính xác, lần lượt 0.756, 0.843 và 0.839, và không lớp nào bị bỏ sót.

Trên 2a, hai lớp chân và lưỡi khó nhất. Điều này hợp với sinh lý, vì hai lớp này không có dấu hiệu lệch bán cầu rõ như hai lớp tay.

---

## Slide 20. Ablation (1 phút 30)

Em bỏ lần lượt từng thành phần để xem mỗi mức thích ứng đóng góp bao nhiêu, trên bộ dữ liệu nào.

Trên BCI IV-2a, bỏ mức nào cũng giảm: bỏ RA còn 70.23%, bỏ căn chỉnh đặc trưng còn 71.17%, bỏ IM-TTA còn 71.22%, nên hai mức căn chỉnh sửa những phần khác nhau của dịch chuyển. Trên 2b, hai mức chồng lấn nhau, chỉ khi bỏ cả hai thì độ chính xác mới giảm rõ. Trên Zhou2016, căn chỉnh đặc trưng gánh phần chính.

Bỏ riêng AutoDIAL mà giữ các loss thì Giai đoạn 1 giảm trên cả bốn bộ. Sau IM-TTA khoảng cách hẹp lại, vì IM-TTA cũng điều chỉnh lớp chuẩn hóa, nhưng mô hình đầy đủ vẫn cao hơn trên cả bốn bộ.

Không mức nào đơn lẻ đủ cho mọi bộ dữ liệu, nên các mức cần được kết hợp.

**Ghi chú:**

- Bỏ RA trên Zhou tăng lên 85.89 nhưng chiều chênh đổi dấu giữa các seed.
- AutoDIAL sau IM-TTA: +0.6 đến +1.8 điểm, chưa có ý nghĩa thống kê.
- Cột “Bỏ RA và DA” là kết quả Giai đoạn 1 từ một đợt chạy sau.

---

## Slide 21. Mức tăng của IM-TTA (45 giây)

Hình này là mức tăng của IM-TTA theo từng người đích. Mức tăng lớn nhất rơi vào những người mà Giai đoạn 1 còn yếu nhất. Trên 2b, Giai đoạn 1 vốn đã tốt nên thay đổi nhỏ, theo cả hai chiều.

---

## Slide 22. Độ trôi trên OpenBMI (1 phút 30)

Trên OpenBMI có một kết quả bất thường: mô hình đầy đủ với tham chiếu RA cố định đạt 79.75%, thấp hơn cả bản bỏ RA và bản chỉ học trên nguồn.

Để tìm nguyên nhân, em làm trắng cả hai buổi bằng tham chiếu của buổi 1 rồi so năng lượng trial. Trục ngang là tỉ số năng lượng buổi 2 trên buổi 1. Trên OpenBMI, trung vị là 1.64 lần, còn ba bộ còn lại xấp xỉ 1. Năng lượng thô gần như không đổi, nên cái thay đổi giữa hai ngày là hiệp phương sai không gian, và tham chiếu cố định không còn làm trắng đúng.

Khi ước lượng lại tham chiếu từ chính các trial không nhãn của từng buổi, OpenBMI tăng từ 79.75 lên 83.62%, ở mọi seed, và mức tăng lớn dần theo độ trôi. Với cùng một người, dịch chuyển giữa các ngày có thể gây hại không kém dịch chuyển giữa các người, nên căn chỉnh cần được cập nhật theo buổi.

**Ghi chú:**

- Đây là phân tích làm sau các thí nghiệm chính, chưa hiệu chỉnh Holm.
- Tham chiếu theo buổi cần cả buổi đánh giá nên hiện chỉ dùng được offline. Cập nhật theo buổi là ý của RA gốc; cái mới là đo được khi nào tham chiếu cố định hỏng.

---

## Slide 23. Kết luận (1 phút 30)

Về những gì bài đã trả lời: không cần nhãn của người mới, độ chính xác tăng rõ, đạt 75.66% trên bài toán 4 lớp, cao nhất trên 2a và 2b, và chỉ mất 0.7 đến 2.4 điểm khi chạy trực tuyến. Sang buổi mới, mô hình vẫn còn lệch; IM-TTA bù được phần này, và trên OpenBMI căn chỉnh cần được cập nhật theo buổi.

Về những gì còn để ngỏ: trên Zhou2016, T-TIME vẫn nhỉnh hơn; OpenBMI chưa có phương pháp so sánh; cập nhật căn chỉnh theo buổi hiện chỉ chạy offline; và mọi thí nghiệm làm trên người khỏe mạnh với dữ liệu ghi sẵn. Bước tiếp theo là thử trên bệnh nhân và trong vòng kín.

Thông điệp chính của bài là: khi người dùng mới không có nhãn, trở ngại chính là dịch chuyển phân bố chứ không phải năng lực của mô hình. Em xin cảm ơn thầy cô đã lắng nghe.
