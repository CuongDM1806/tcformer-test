# Kịch bản thuyết trình: SSM-DAN

**Tên bài:** SSM-DAN — giải mã EEG tưởng tượng vận động (MI-EEG) giữa các chủ thể bằng mô hình không gian trạng thái chọn lọc và thích ứng nhiều mức, không cần nhãn của người dùng mới.

Mỗi phần gồm ba mục:
- **Slide:** nội dung nên đặt lên slide.
- **Nói:** lời thuyết trình gợi ý.
- **Ghi chú:** điều cần nhớ, thường là để tránh nói quá mức.

Mọi con số đều lấy từ bài, là trung bình 3 seed (0, 1, 2) và tính theo từng người trước rồi mới lấy trung bình.

Thời lượng gợi ý: khoảng 15–20 phút, chia làm 10 phần.

---

## 1. Bối cảnh: vì sao bài toán này quan trọng (1–2 phút)

**Slide:** BCI tưởng tượng vận động · ứng dụng trong phục hồi chức năng, giao tiếp, điều khiển · trở ngại: mỗi người dùng mới phải hiệu chuẩn có nhãn.

**Nói:**
> BCI tưởng tượng vận động đọc ý định cử động từ EEG đo trên da đầu, khi người dùng chỉ tưởng tượng chứ không cử động thật. Ứng dụng chính là phục hồi chức năng sau đột quỵ, hỗ trợ giao tiếp và điều khiển thiết bị.
>
> Khó khăn nằm ở chỗ tín hiệu ERD/ERS rất yếu, không ổn định, và khác nhau giữa người này với người kia, thậm chí giữa các buổi đo của cùng một người. Một bộ giải mã huấn luyện trên những người cũ thường giảm mạnh độ chính xác khi gặp người mới.
>
> Cách làm phổ biến hiện nay là bắt người dùng mới ghi một buổi hiệu chuẩn có nhãn trước khi dùng. Với bệnh nhân, đây là một gánh nặng thật: họ dễ mệt, khả năng tập trung tưởng tượng có hạn, và một liệu trình phục hồi thường kéo dài qua nhiều ngày.
>
> Vì vậy câu hỏi của em là: **có thể giải mã cho một người dùng mới mà không cần bất kỳ nhãn nào của người đó không?**

---

## 2. Khoảng trống nghiên cứu (4 phút)

> **Lưu ý:** gần như mọi thành phần em dùng đều đã có (Mamba/SSM, RA, AutoDIAL, MMD, đối kháng, InfoMax, Tent). Khoảng trống của bài nằm ở những câu hỏi mà người đưa BCI vào sử dụng thật còn chưa có lời đáp, không nằm ở việc "chưa ai dùng mô hình X". Hai ý chính dưới đây đi theo hành trình của một người dùng mới: từ buổi đầu tiên đến các buổi tập sau.

**Slide:** mỗi ý một khung ba dòng: Bối cảnh · Khoảng trống · Đóng góp.

### Ý 1. Giải mã cho người dùng mới mà không cần hiệu chuẩn có nhãn

**Bối cảnh.** Từ CSP, FBCSP đến EEGNet, EEG Conformer, ATCNet hay TCFormer, phần lớn bộ giải mã MI-EEG được thiết kế cho học có giám sát: học trên dữ liệu có nhãn của những người đã hiệu chuẩn, rồi dùng nguyên cho người mới.

**Khoảng trống.** Tín hiệu của hai người khác nhau ngay từ tín hiệu thô, do giải phẫu đầu và vị trí điện cực, và khác biệt này còn lại trong đặc trưng mà mạng học được. Vì vậy mô hình giảm độ chính xác rõ trên người mới, và cách khắc phục thường là bắt người đó ghi thêm một phiên hiệu chuẩn có nhãn gồm hàng trăm lần thử. Phiên này tốn kém và gây mệt mỏi cho người dùng mới, nên khó áp dụng trong thực tế. Đã có những cách thay thế dùng EEG không nhãn của người mới: căn chỉnh tín hiệu kết hợp thích ứng miền khi huấn luyện, như RMETNet, hoặc thích ứng lúc kiểm thử, như T-TIME và BFT. Tuy vậy, độ chính xác của các cách này trên người dùng mới vẫn chưa cao.

**Đóng góp.** Bài đề xuất một quy trình chỉ dùng EEG không nhãn của người mới: các buổi đã ghi trước được dùng để căn chỉnh tín hiệu và kéo đặc trưng về gần người nguồn ngay khi huấn luyện, còn buổi đang dùng được dùng để tinh chỉnh nhẹ mô hình lúc kiểm thử. Trong cùng giao thức, cách làm này cho độ chính xác cao hơn các mô hình học có giám sát trên cả ba bộ dữ liệu chuẩn, và cao hơn RMETNet, T-TIME, BFT trên BCI IV-2a và BCI IV-2b, kể cả khi thích ứng trực tuyến từng lần thử.

### Ý 2. Khác biệt giữa các buổi đo của cùng một người

**Bối cảnh.** Tín hiệu EEG của cùng một người cũng thay đổi theo ngày, vì điện cực được gắn lại và trạng thái của người dùng khác đi. Mô hình luôn được chuẩn bị trên các buổi cũ nhưng dùng trên một buổi mới.

**Khoảng trống.** Các nghiên cứu hiện nay chủ yếu xử lý khác biệt giữa người với người. Dữ liệu của người mới thường được căn chỉnh một lần rồi giữ nguyên, nên chưa rõ nó còn đúng ở buổi sau hay không.

**Đóng góp.** Bài tách dữ liệu của người mới theo thời gian: buổi cũ để huấn luyện, buổi mới để thích ứng và đánh giá. Kết quả cho thấy sang buổi mới, mô hình vẫn cần được tinh chỉnh thêm. Trên OpenBMI, tín hiệu trôi rõ giữa hai ngày khiến căn chỉnh ban đầu không còn đúng, và cập nhật căn chỉnh theo từng buổi khắc phục được điều này.

**Ghi chú:**
- Cập nhật tham chiếu theo buổi **không phải ý tưởng mới**: RA gốc đã làm vậy. Cái mới là phân tích cho thấy khi nào tham chiếu cố định thất bại, vì sao, và đo được mức trôi.
- Phân tích độ trôi được làm sau các thí nghiệm chính và chưa hiệu chỉnh Holm. Tham chiếu theo buổi cần cả buổi đo, nên hiện chỉ dùng được offline.
- Không nói "chưa ai xử lý khác biệt giữa các phiên": T-TIME, BFT và RA gốc đều đã xử lý.

### Ý 3. Con số độ chính xác có phản ánh điều kiện sử dụng thật

**Bối cảnh.** Người triển khai dựa vào các con số công bố để chọn phương pháp. Tuy nhiên nhiều kết quả được đo trong điều kiện dễ hơn thực tế: huấn luyện và kiểm thử trong cùng một buổi, đưa dữ liệu của người được kiểm thử vào huấn luyện, chỉ làm bài toán hai lớp, hoặc chọn mô hình dựa trên nhãn của chính người đó.

**Khoảng trống.** Vì giao thức mỗi bài một khác, các con số không so sánh được với nhau và thường lạc quan hơn những gì người dùng mới thực sự nhận được.

**Đóng góp.** Bài dùng giao thức để riêng từng người theo thứ tự thời gian: nhãn của người mới không được dùng ở bất kỳ bước nào, kể cả khi chọn mô hình, và buổi đánh giá luôn là một ngày sau. Mọi phương pháp so sánh được chạy lại trong cùng điều kiện và được xếp theo lượng dữ liệu của người mới mà chúng được phép dùng. Khi chạy lại như vậy, độ chính xác của nhiều phương pháp thấp hơn số công bố (Bảng 7); còn ở những chỗ giao thức gốc tương tự, sai khác chỉ trong khoảng ba điểm, cho thấy kết quả chạy lại đáng tin.

### Ý 4. Bộ giải mã có cần lớn để đạt độ chính xác cao (ý phụ)

**Bối cảnh.** Các bộ giải mã gần đây dựa vào Transformer, vốn có chi phí tăng theo bình phương độ dài chuỗi và cần nhiều dữ liệu hơn mức một bộ EEG thường có. Mô hình không gian trạng thái (Mamba) có chi phí tuyến tính và đã được thử cho MI, như MI-Mamba.

**Khoảng trống.** Các so sánh hiện có khác nhau ở nhiều thành phần cùng lúc, nên chưa tách được riêng phần đóng góp của bộ mã hóa thời gian.

**Đóng góp.** SSM-DAN giữ nguyên toàn bộ TCFormer và chỉ thay Transformer bằng SSM chọn lọc hai chiều. Khi chỉ học trên người khác, mô hình đạt 62.69% so với 61.15% của TCFormer trên BCI IV-2a, với ít hơn khoảng một phần tư số tham số. Điều này cho thấy độ chính xác không đòi hỏi một bộ mã hóa lớn hơn, và phần tăng quyết định đến từ thích ứng.

**Ghi chú:**
- Không nói "chưa ai dùng Mamba cho EEG" (MI-Mamba đã có) và không nói "chưa ai kết hợp UDA với TTA cho EEG" (bài không khẳng định điều này).
- Ý 4 là ý phụ; nếu thiếu thời gian thì bỏ qua.

---

## 3. Tóm lại: bài giải quyết được đến đâu (1 phút)

**Slide:** một bảng hai cột.

| Đã trả lời | Còn để ngỏ |
|---|---|
| Không cần nhãn, độ chính xác 4 lớp tăng rõ và giữ được khi chạy trực tuyến; mức cần sửa thay đổi theo bộ dữ liệu (Ý 1) | Trên Zhou2016, T-TIME vẫn nhỉnh hơn; chưa so với hiệu chuẩn có nhãn |
| Dịch chuyển giữa các buổi vẫn còn sau khi đã thích nghi; IM-TTA xử lý phần trôi nhỏ, còn tham chiếu căn chỉnh cần cập nhật theo buổi khi cấu trúc không gian trôi (Ý 2) | Cập nhật tham chiếu hiện chỉ chạy offline; là phân tích làm sau |
| Có một bộ số so sánh công bằng dưới giao thức sát thực tế (Ý 3) | OpenBMI chưa có phương pháp so sánh |

**Nói:**
> Bài chưa giải quyết trọn vẹn việc bỏ hiệu chuẩn, và mọi thí nghiệm vẫn làm trên người khỏe mạnh với dữ liệu đã ghi sẵn. Nhưng với người triển khai, bài đưa ra ba điều cụ thể: một mức độ chính xác đo đúng điều kiện thật, lý do nên kết hợp nhiều mức thích ứng, và bằng chứng rằng căn chỉnh cần được cập nhật theo ngày. Tiếp theo em trình bày mô hình, rồi đến các thí nghiệm trả lời từng ý.

---

## 4. Mô hình: kiến trúc và lý do chọn (3 phút)

**Slide:** Hình 1 (backbone và adaptation head).

### 4.1. Backbone

| Thành phần | Làm gì | Vì sao chọn |
|---|---|---|
| Tích chập thời gian đa thang đo (kernel 20/32/64) + lọc không gian depthwise | Trích mẫu phổ–không gian ở nhiều thang thời gian | Nhịp cảm giác–vận động nằm ở dải tần khác nhau tùy người. Dùng nhiều kernel thì không phải chọn băng tần riêng cho từng người. Phần này giữ nguyên từ TCFormer. |
| SSM chọn lọc hai chiều (5 khối, quét xuôi và ngược xen kẽ) | Tổng hợp ngữ cảnh của cả trial | Các tham số Δ, B, C **phụ thuộc vào đầu vào**, nên ở mỗi bước mô hình tự quyết định giữ bao nhiêu thông tin. Cách này phù hợp với ERD/ERS, vốn diễn biến dần theo thời gian trong trial. Chi phí tuyến tính theo độ dài, ít tham số hơn Transformer. Điều này có lợi khi chỉ có ít người nguồn. |
| Ghép cục bộ–toàn cục + TCN 2 khối | Giữ bằng chứng cục bộ của từng thang đo bên cạnh ngữ cảnh toàn cục | TCN là thành phần phổ biến trong các bộ giải mã MI: trường nhìn rộng nhanh, ít tham số, huấn luyện ổn định. |

**Nói:**
> Em không thiết kế backbone từ đầu. Em lấy TCFormer, một mô hình đã chứng minh hiệu quả, giữ nguyên phần tích chập và TCN, và **chỉ thay Transformer bằng SSM chọn lọc**. Như vậy, khi so sánh với TCFormer, khác biệt chủ yếu chỉ nằm ở bộ mã hóa thời gian.

### 4.2. Adaptation head và ba mức thích ứng

**Slide:** Hình 2 (hai giai đoạn).

| Mức | Thành phần | Ý tưởng | Vì sao chọn |
|---|---|---|---|
| Tín hiệu | **Riemannian alignment** | Làm trắng mỗi trial bằng trung bình Riemann của hiệp phương sai: X̃ = R̄^(-1/2) X | Không cần nhãn, không có tham số học, lấy tham chiếu từ chính dữ liệu không nhãn của người đó |
| Đặc trưng | **AutoDIAL** | Nguồn chuẩn hóa bằng (μ_s, σ_s), đích bằng thống kê trộn μ_α = αμ_t + (1−α)μ_s; γ, β dùng chung; α học riêng cho từng nhóm | BatchNorm thường chỉ cho hai lựa chọn cố định: giữ nguyên chênh lệch nguồn–đích hoặc xóa hẳn. AutoDIAL **học mức độ** này, mỗi nhóm chỉ tốn 1 tham số |
| Đặc trưng | **MK-MMD + đối kháng (GRL)**, thêm tMMD trên đầu ra TCN | Kéo phân bố đặc trưng nguồn và đích lại gần nhau | MMD so sánh qua kernel cố định; discriminator tự học điểm khác biệt. Mỗi cách bắt được phần mà cách kia bỏ sót |
| Quyết định | **IM-TTA** | Tối thiểu hóa InfoMax (tin cậy + đa dạng), **chỉ cập nhật γ, β của BatchNorm trong backbone** | Kết hợp loss của SHOT với ý của Tent là chỉ chỉnh lớp chuẩn hóa, nên mô hình không đi quá xa bản đã học. Thành phần đa dạng ngăn mọi dự đoán dồn về một lớp |

**Hai giai đoạn,** sắp theo thứ tự thời gian mà dữ liệu đích xuất hiện:
- **Giai đoạn 1:** dùng nguồn có nhãn và **các phiên trước** của người đích (không nhãn).
- **Giai đoạn 2 (IM-TTA):** dùng **phiên đang giải mã** (không nhãn). Có hai chế độ:
  - **offline:** cả phiên, 5 bước Adam;
  - **online:** từng trial, cửa sổ 8 trial, 1 bước Adam sau mỗi dự đoán. Không dùng tín hiệu tương lai, giống T-TIME và BFT.

**Nói:**
> Mỗi thành phần được đặt đúng vào lúc dữ liệu của nó có sẵn trong thực tế. Lúc huấn luyện, ta có các buổi đo trước của người dùng, nên dùng chúng để căn chỉnh đặc trưng. Vào ngày sử dụng, ta chỉ có tín hiệu không nhãn của buổi đó, nên chỉ điều chỉnh một phần rất nhỏ của mô hình là các tham số BatchNorm.

**Ghi chú:** khi được hỏi "cái gì là của em", trả lời rõ ràng:
- RA, AutoDIAL, MMD, DANN, InfoMax và Tent đều là phương pháp đã có, và bài đều trích dẫn.
- Phần của em là:
  - thay Transformer bằng SSM trong khung TCFormer;
  - ghép các thành phần trên thành một khung ba mức có thứ tự theo thời gian, chạy được cả offline lẫn online;
  - giao thức đánh giá và việc chạy lại các baseline;
  - các phân tích ablation, AutoDIAL và độ trôi năng lượng.

---

## 5. Thiết lập thí nghiệm và lý do (2 phút)

### 5.1. Bốn bộ dữ liệu và lý do chọn

| Bộ | Người | Kênh | Lớp | Vai trò |
|---|---|---|---|---|
| BCI IV-2a | 9 | 22 | 4 | Chuẩn phổ biến nhất, bài toán 4 lớp khó |
| BCI IV-2b | 9 | 3 | 2 | Kiểm tra phương pháp còn có ích không khi **chỉ có 3 điện cực** |
| Zhou2016 | 4 | 14 | 3 | Các phiên cách nhau từ vài ngày đến vài tháng |
| OpenBMI | 54 | 62 | 2 | Tập lớn hơn nhiều, **chỉ dùng cho ablation**, để kiểm tra các kết luận có đứng vững không |

### 5.2. Giao thức LOSO theo thời gian (Bảng 2)

- Mỗi fold để riêng 1 người làm đích; những người còn lại là nguồn có nhãn.
- Người đích: **phiên trước** dùng không nhãn ở Giai đoạn 1; **phiên sau** chỉ dùng cho IM-TTA (không nhãn) rồi chấm điểm.
- Checkpoint được chọn theo độ chính xác validation trên **nguồn**, không dùng nhãn đích.
- Mọi siêu tham số giống nhau ở mọi fold. Trọng số các loss không được tinh chỉnh trên nhãn đích.

**Nói:**
> Giao thức này mô phỏng đúng tình huống triển khai: một người mới đến, không có nhãn, và được giải mã vào một ngày khác với ngày dữ liệu cũ được ghi. Nếu dùng nhãn đích ở bất kỳ bước nào, kể cả chỉ để chọn checkpoint, kết quả sẽ lạc quan hơn thực tế.

### 5.3. So sánh công bằng: nhóm theo quyền truy cập dữ liệu đích

| Nhóm | Baseline | Đối chứng SSM-DAN tương ứng |
|---|---|---|
| Chỉ dùng nguồn | EEG Conformer, ATCNet, TCFormer, EEGEncoder, SATrans-Net | SSM-DAN (source-only) |
| UDA | RMETNet | SSM-DAN (Giai đoạn 1 UDA) |
| TTA online | T-TIME, BFT | SSM-DAN (source + IM-TTA, **online**) |
| Đầy đủ | — | SSM-DAN online và offline |

**Nói:**
> Em không so mô hình đầy đủ của mình với các phương pháp vốn được dùng ít dữ liệu đích hơn. Mỗi baseline được đặt cạnh **biến thể SSM-DAN có cùng quyền truy cập dữ liệu đích**. Ví dụ, T-TIME và BFT không dùng dữ liệu đích khi huấn luyện và thích ứng từng trial một. Vì vậy đối chứng của chúng là SSM-DAN chỉ train trên nguồn, rồi chạy IM-TTA ở chế độ online.

### 5.4. Thống kê

- Báo cáo accuracy, κ, ITR, recall theo lớp và macro-F1.
- Kiểm định Wilcoxon chính xác hai phía, hiệu chỉnh Holm trong từng nhóm.
- **Giới hạn cần nói rõ:** với n người, p nhỏ nhất có thể đạt là 2/2ⁿ. Với 9 người thì p nhỏ nhất là 0.0039; với 4 người (Zhou2016) là 0.125. Vì vậy **trên Zhou2016, không khác biệt nào có thể đạt ý nghĩa thống kê.**
- Mỗi cấu hình chạy với 3 seed (0, 1, 2).

---

## 6. Kết quả chính (3 phút)

**Slide:** một bảng tóm tắt từ Bảng 4–6 (accuracy, %).

| | Source-only tốt nhất | RMETNet | T-TIME | BFT | SSM-DAN online | **SSM-DAN offline** |
|---|---|---|---|---|---|---|
| BCI IV-2a | 62.69 (SSM-DAN src-only) | 57.97 | 66.00 | 62.73 | 73.23 | **75.66** |
| BCI IV-2b | 81.16 (TCFormer) | 79.72 | 78.76 | 81.19 | 83.69 | **84.35** |
| Zhou2016 | 77.56 (Conformer) | 78.89 | **85.00** | 81.89 | 82.78 | 83.94 |

**Nói theo thứ tự này:**

1. **Backbone tự nó đã ngang Transformer:**
   > Chỉ train trên nguồn, SSM-DAN đạt 62.69% trên BCI IV-2a, so với TCFormer là 61.15%. Hai mô hình dùng chung phần tích chập, nhưng SSM-DAN ít hơn khoảng một phần tư số tham số: 98.4K so với 127.2K.
2. **Phần lớn mức tăng đến từ thích ứng:**
   > Thích ứng thêm khoảng 13 điểm trên BCI IV-2a, từ 62.69 lên 75.66. Mô hình đầy đủ vượt **mọi mô hình chỉ dùng nguồn trên cả 9 người**, với p_Holm = 0.027.
3. **So trong từng nhóm:**
   - **UDA:** Giai đoạn 1 của SSM-DAN vượt RMETNet trên **cả 9 người** của 2a, trung bình hơn 13 điểm.
   - **TTA online:** SSM-DAN (source + IM-TTA) chính xác nhất trên 2a.
     - So với BFT: hơn trên 7/9 người, nhưng sau hiệu chỉnh Holm thì p = 0.055, **chưa đạt ý nghĩa**.
     - Trên 2b: vượt BFT có ý nghĩa, ở cả 9 người.
4. **Online so với offline:**
   > Ở chế độ online, mô hình đầy đủ chỉ mất 0.7–2.4 điểm so với offline. Trên 2a, nó vẫn hơn baseline mạnh nhất khoảng 7 điểm. Nghĩa là ưu thế này không phụ thuộc vào việc phải thấy trước cả phiên đánh giá.
5. **Nói thẳng điểm yếu, Zhou2016:**
   > Trên Zhou2016, T-TIME đạt cao nhất (85.00%). SSM-DAN offline kém khoảng 1 điểm, online kém khoảng 2 điểm. Bộ này chỉ có 4 người và 14 kênh, nên có ít người nguồn để học và ít kênh để căn chỉnh không gian. Trong điều kiện đó, các phương pháp thích ứng theo phiên đánh giá cho kết quả gần nhau. Ngoài ra, với 4 người thì không khác biệt nào có thể đạt ý nghĩa thống kê.

**Confusion matrix (Hình 3):**
> IM-TTA dùng loss entropy, nên có nguy cơ dồn mọi dự đoán vào vài lớp. Em kiểm tra điều này bằng confusion matrix trung bình 3 seed. Macro-F1 bám sát accuracy: 0.756, 0.843 và 0.839, và không lớp nào bị bỏ sót. Trên 2a, hai lớp feet và tongue có recall thấp nhất. Điều này hợp lý về mặt sinh lý, vì hai lớp này không có dấu hiệu lệch bán cầu rõ như hai lớp tay.

**So với kết quả đã công bố (Bảng 7):**
> Kết quả chạy lại của các baseline thấp hơn số công bố trên 2a. Nguyên nhân là giao thức gốc dễ hơn: T-TIME và BFT công bố trên bài toán 2 lớp, EEGEncoder gộp dữ liệu của người test vào huấn luyện. Còn khi giao thức tương tự, như benchmark của TCFormer, thì kết quả chạy lại chênh trong khoảng 3 điểm. Điều này cho thấy việc chạy lại là đáng tin.

---

## 7. Ablation: mỗi thí nghiệm trả lời câu hỏi gì (3 phút)

**Slide:** Bảng 8 (11 cột). Chỉ nên tô đậm vài cột chính.

| Thí nghiệm | Câu hỏi nó trả lời | Kết quả |
|---|---|---|
| Source-only | Riêng backbone làm được đến đâu? | Thấp nhất trên 2a, 2b và Zhou |
| Bỏ RA | Căn chỉnh tín hiệu có cần không? | 2a giảm (70.23 so với 75.66); 2b gần như không đổi; Zhou thì **tăng** (85.89), nhưng chiều chênh lệch đổi dấu giữa các seed |
| Bỏ DA (AutoDIAL + các loss) | Căn chỉnh đặc trưng có cần không? | 2a giảm (71.17); Zhou giảm (82.00) |
| Bỏ RA và DA | Hai mức có thay thế được cho nhau không? | Trên 2b, chỉ khi bỏ cả hai thì độ chính xác mới giảm rõ |
| **Bỏ AutoDIAL** (giữ các loss) | Riêng lớp chuẩn hóa có đóng góp không? | Giai đoạn 1 giảm trên cả 4 bộ, từ 1.2 đến 4.2 điểm. Sau IM-TTA vẫn kém mô hình đầy đủ trên cả 4 bộ, nhưng khoảng cách hẹp lại |
| Bỏ TTA | Thích ứng lúc kiểm thử có cần không? | 2a 71.22, Zhou 78.56, OpenBMI 76.05: đều giảm rõ |
| RA theo từng phiên | Tham chiếu cố định có lỗi thời không? | Cao nhất trên 3/4 bộ; OpenBMI tăng từ 79.75 lên **83.62** |

**Nói:**
> Em bỏ lần lượt từng thành phần để trả lời một câu hỏi: **mỗi mức thích ứng đóng góp bao nhiêu, trên bộ dữ liệu nào?**
>
> Kết quả cho thấy mỗi bộ dữ liệu có một kiểu riêng:
> - **BCI IV-2a:** căn chỉnh tín hiệu và căn chỉnh đặc trưng sửa những phần khác nhau của dịch chuyển, nên bỏ mức nào cũng giảm.
> - **BCI IV-2b:** hai mức chồng lấn nhau. Chỉ cần một mức là gần như đủ, và chỉ khi bỏ cả hai thì độ chính xác mới giảm rõ.
> - **Zhou2016:** căn chỉnh đặc trưng gánh phần chính.
>
> Vì vậy, **không có mức nào đơn lẻ đủ cho mọi bộ dữ liệu**. Đó là lý do nên kết hợp các mức.
>
> Về IM-TTA: đây là bước có tác động nhất quán nhất. Hình 4 cho thấy mức tăng lớn nhất rơi vào những người mà Giai đoạn 1 còn yếu nhất. Trên 2b, Giai đoạn 1 vốn đã tốt, nên thay đổi nhỏ theo cả hai chiều.
>
> Về AutoDIAL: bỏ nó thì độ chính xác Giai đoạn 1 giảm trên cả bốn bộ. Sau IM-TTA khoảng cách hẹp lại, vì IM-TTA cũng điều chỉnh lớp chuẩn hóa, nhưng mô hình đầy đủ vẫn cao hơn trên cả bốn bộ.

**Ghi chú:**
- Sau IM-TTA, khoảng cách của AutoDIAL là +0.6 đến +1.8 điểm, **chưa có ý nghĩa thống kê**. OpenBMI chỉ sát ngưỡng (p = 0.048, chưa hiệu chỉnh). Hãy nói "cao hơn", không nói "cao hơn có ý nghĩa".
- Cột "Bỏ RA và DA" là kết quả Giai đoạn 1, từ một đợt chạy sau (chú thích b).

---

## 8. Phát hiện về thời gian: tham chiếu RA bị trôi trên OpenBMI (2 phút)

**Slide:** Hình 5 (độ trôi năng lượng so với mức tăng).

**Nói:**
> Trên OpenBMI có một kết quả bất thường. Mô hình đầy đủ với RA cố định (79.75%) lại thua cả bản bỏ RA (83.46%) và bản source-only (80.71%). Em phân tích thêm để tìm nguyên nhân.
>
> Sau khi làm trắng bằng tham chiếu cố định, năng lượng trial của phiên đánh giá trên OpenBMI tăng lên **trung vị 1.64 lần** so với phiên tham chiếu. Trên các bộ khác, tỉ lệ này xấp xỉ 1. Trong khi đó, năng lượng thô gần như không đổi. Như vậy, cái thay đổi là **hiệp phương sai không gian giữa hai ngày**, và tham chiếu cố định không còn làm trắng đúng.
>
> Khi ước lượng lại tham chiếu từ chính các trial không nhãn của từng phiên, OpenBMI tăng gần 4 điểm **ở mọi seed**. Trên các người của OpenBMI, mức tăng lớn dần theo độ trôi.
>
> Ý nghĩa: với cùng một người, dịch chuyển giữa các ngày có thể gây hại không kém dịch chuyển giữa các người. Vì vậy căn chỉnh nên được theo dõi theo thời gian, chứ không phải hiệu chuẩn một lần rồi để đó. Điều này cũng phù hợp với RA gốc, vốn đưa tâm theo từng phiên.

**Ghi chú:**
- Đây là phân tích thực hiện **sau** các thí nghiệm chính và chưa hiệu chỉnh Holm. Phải nói rõ điều này.
- Tham chiếu theo từng phiên dùng cả phiên đánh giá, nên **chỉ áp dụng được ở chế độ offline**.

---

## 9. Ý nghĩa và đóng góp: bài đã trả lời được gì (1–2 phút)

**Slide:** nhắc lại các ý ở phần 2, mỗi ý một câu kết luận.

| Ý | Kết luận ngắn |
|---|---|
| 1. Không cần nhãn | 75.66% (4 lớp, 2a), cao nhất trên 2a và 2b; trực tuyến chỉ mất 0.7–2.4 điểm |
| 2. Khác biệt giữa các buổi | Luôn còn phần trôi vào ngày sử dụng; IM-TTA bù được, và trên OpenBMI tham chiếu cần cập nhật theo buổi (79.75 → 83.62) |
| 3. Con số đáng tin | Giao thức không dùng nhãn đích, mọi baseline chạy lại cùng điều kiện |
| 4. Bộ giải mã | SSM ngang Transformer với ít tham số hơn; phần tăng chính đến từ thích ứng |

**Nói:**
> Thông điệp chính của bài: khi người dùng mới không có nhãn, **trở ngại chính là dịch chuyển phân bố, chứ không phải năng lực của mô hình**. Vì vậy, thay vì làm encoder ngày càng lớn, câu hỏi quan trọng hơn là đưa bộ giải mã đến với người dùng mới bằng cách nào và ở mức nào.
>
> Về ứng dụng lâm sàng: SSM-DAN bắt đầu từ mô hình học trên người khác và thích ứng bằng chính tín hiệu không nhãn của người dùng mới. Vì vậy có thể bắt đầu giải mã mà không cần buổi hiệu chuẩn có nhãn. Ngoài ra, tham chiếu theo phiên theo kịp độ trôi qua nhiều ngày của một liệu trình.

---

## 10. Hạn chế và hướng phát triển (1 phút)

**Nói (tự nêu ra, đừng đợi bị hỏi):**
- **Zhou2016:** T-TIME vẫn chính xác nhất. Với 4 người thì không khác biệt nào đạt ý nghĩa thống kê.
- **BCI IV-2b:** chỉ có 3 kênh và các phiên dịch chuyển ít, nên các phương pháp cho kết quả sát nhau.
- **OpenBMI:** chưa chạy baseline nào, nên kết luận trên bộ này chỉ là ablation nội bộ. Bài cũng nói rõ điều này ở phần Kết luận.
- **Tham chiếu RA theo phiên** cần cả phiên đánh giá, nên chỉ dùng được offline.
- Mọi thí nghiệm làm trên người khỏe mạnh và đánh giá offline. **Bước tiếp theo là thử trên bệnh nhân và trong vòng kín (closed-loop).**

---

## Phụ lục A. Câu hỏi thầy cô có thể hỏi

**1. Mamba đã có cho EEG rồi, vậy cái mới ở đâu?**
> Đúng, MI-Mamba và ST-Mamba đã có và em đã trích dẫn. Cái mới không nằm ở việc dùng SSM. Nó nằm ở chỗ em đưa SSM vào một khung thích ứng ba mức và đánh giá trong một giao thức chặt chẽ. Về backbone, em giữ mọi phần của TCFormer, chỉ thay Transformer, để so sánh trực tiếp. Kết quả là độ chính xác tương đương với ít tham số hơn khoảng một phần tư.

**2. Các thành phần đều có sẵn, vậy đóng góp là gì?**
> Đóng góp gồm ba phần. Thứ nhất là ghép các thành phần theo đúng thứ tự thời gian mà dữ liệu đích xuất hiện, chạy được cả offline lẫn online. Thứ hai là một giao thức không dùng nhãn đích, kèm việc chạy lại mọi baseline. Thứ ba là các phân tích: mức nào quan trọng trên bộ dữ liệu nào, AutoDIAL tác động ở đâu, và vì sao tham chiếu RA cố định thất bại trên OpenBMI.

**3. So SSM-DAN offline với T-TIME/BFT online có công bằng không?**
> Bài không so như vậy. Đối chứng của T-TIME và BFT là SSM-DAN (source + IM-TTA) chạy online: cũng không dùng dữ liệu đích khi huấn luyện và cũng thích ứng từng trial. Mô hình đầy đủ cũng được báo cáo ở chế độ online, để đo cái giá phải trả khi triển khai theo thời gian thực.

**4. Bỏ RA trên Zhou2016 lại cao hơn, sao vẫn giữ RA?**
> Với 4 người, chiều chênh lệch đổi dấu giữa các seed, nên kết quả này không ổn định. Trên 2a, RA giúp rõ ràng. Kết luận của bài là mỗi mức có vai trò khác nhau tùy bộ dữ liệu, không có mức nào tốt nhất ở mọi nơi.

**5. Nếu IM-TTA bù lại được phần lớn tác dụng của AutoDIAL, có cần AutoDIAL không?**
> AutoDIAL làm Giai đoạn 1 tốt hơn trên cả bốn bộ, tức là mô hình bắt đầu thích ứng từ một điểm tốt hơn. Điều này quan trọng nhất khi ít dữ liệu đánh giá, ví dụ những trial đầu tiên của một phiên online. Sau IM-TTA, mô hình đầy đủ vẫn cao hơn trên cả bốn bộ, dù khoảng cách chưa có ý nghĩa thống kê.

**6. Vì sao chỉ cập nhật BatchNorm khi TTA?**
> Để mô hình đã thích ứng không đi quá xa mô hình đã học, theo ý tưởng của Tent. Cách này cũng nhẹ, nên phù hợp với việc cập nhật từng trial khi chạy online.

**7. Vì sao số chạy lại của baseline thấp hơn số trong bài gốc?**
> Vì giao thức gốc dễ hơn: train và test cùng phiên, gộp dữ liệu người test vào huấn luyện, hoặc chỉ làm 2 lớp (Bảng 7). Khi giao thức tương tự, như benchmark của TCFormer, kết quả chạy lại chênh trong khoảng 3 điểm.

**8. Mỗi kết quả chạy mấy seed? p-value tính thế nào?**
> Mỗi cấu hình chạy 3 seed. Số liệu được lấy trung bình theo từng người trước, rồi mới kiểm định Wilcoxon chính xác và hiệu chỉnh Holm trong từng nhóm.

---

## Phụ lục B. Các con số nên nhớ

- **Accuracy offline:** 2a 75.66% (κ 0.675) · 2b 84.35% · Zhou 83.94%.
- **Online:** 2a 73.23 · 2b 83.69 · Zhou 82.78. Mất 0.7–2.4 điểm so với offline.
- **Source-only:** SSM-DAN 62.69 so với TCFormer 61.15 trên 2a; số tham số 98.4K so với 127.2K.
- **Mức tăng nhờ thích ứng trên 2a:** khoảng 13 điểm.
- **RA theo từng phiên:** 2a 77.24 · OpenBMI 83.62 (từ 79.75).
- **Độ trôi năng lượng trên OpenBMI:** trung vị 1.64 lần.
- **Ngưỡng p chính xác nhỏ nhất:** 0.0039 với 9 người · 0.125 với 4 người.
