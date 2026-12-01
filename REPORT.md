# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Triệu Tuấn Minh · **MSSV:** 2A202604123 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.5-flash-lite`

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?

Mọi hệ thống gọi chung chat(), nên dùng cùng lớp client và cấu hình model; theo ghi chú trong llm.py, điểm khác chính là context mà mỗi hệ thống đưa vào. Cache theo model, system prompt, prompt và giới hạn token cũng giúp kết quả chạy lại nhất quán hơn.
Trong benchmark.py, usage được reset trước mỗi lượt chạy hệ thống và lấy lại sau khi hệ thống hoàn tất; usage của bước judge được reset riêng, không tính vào lượt đó. Công bằng ở đây không có nghĩa các hệ thống gọi LLM cùng số lần: số lần gọi, token và độ trễ của chính hệ thống vẫn được đo.

2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?

Header của mỗi trang có url, title, section, prev, next, links, symbols; phần markdown của trang nằm sau header. Khi đọc lại, read_page() còn bổ sung slug và markdown (html_to_page(), read_page()).

3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?

flat RAG dễ gặp khó với multi_hop và cross_component, vì cần ghép thông tin từ nhiều trang; conflict, vì cần tìm và đối chiếu các nguồn mâu thuẫn; và unanswerable, vì cần biết khi nào tài liệu không có câu trả lời để từ chối đoán. Đây là dự đoán, không phải kết quả benchmark—một số câu aggregation vẫn có thể dễ nếu thông tin nằm gọn trong một trang.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| about | 5 |
| best-practices | 7 |
| basics | 8 |
| examples | 13 |
| features | 12 |
| graph-nexus | 3 |
| installing | 10 |
| integrations | 6 |
| site | 1 |
| timeline-js | 24 |
| timeline-react | 21 |
| **Tổng** | **110** |

Trang dài nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) · Trang ngắn nhất: `examples-teammessages` (105 ký tự) · Số cặp gần trùng: 16 · Top symbol: `Chart.load` (12 trang)

Nhận xét (2–4 câu): đặc điểm nào làm chunk-level retrieval khó?

- Nội dung lặp: có 16 cặp gần trùng, chủ yếu giữa tài liệu Timeline JS và React. Top-k có thể bị chiếm bởi các chunk gần giống nhau, trong khi bỏ sót thông tin khác biệt.

- Thông tin rải giữa nhiều trang: câu hỏi như q06, q09 và q14 cần kết hợp nội dung từ nhiều trang; một chunk đơn lẻ có thể chỉ trả lời được một phần.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| … | … | … | … |

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| (dừng ngay bước 1) | | | |
| (phải `follow_links`) | | | |
| q24 hoặc q25 | | | |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn) và kết quả kiểm tra trên trang gốc: …
- Chi phí index wiki (`out/index_costs.json`): … lời gọi, … token vào / … token ra.

## 5. Knowledge graph

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| … | … | … |

- Tỉ lệ triple bị loại: sai ontology …%, sai evidence …%.
- 3 triple hữu ích nhất: …
- 1 triple sai lọt qua bộ lọc, và vì sao lọt: …

## 6. GraphRAG

- q11: trang nào lọt vào subgraph? So với top-6 của flat: …
- Bỏ hub cut-off thì sao (số node, chất lượng câu trả lời): …

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md`:

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng): …
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai: …
3. Điểm hoà vốn của wiki / graph (cách tính và kết quả): …
4. Kiểm tra tay 5 câu: đồng ý với judge …/5. Thiên lệch có thể có khi judge cùng model với generator: …

Giới hạn của kết quả (cỡ mẫu, số lần chạy, giá token có thật hay placeholder): …

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn … vì …"*

(3–5 câu, dựa trên số liệu ở mục 7.)
