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
| q01 (single_hop) | `graph-nexus-integrations-webgl` | 1/1 | 1/1 |
| q06 (multi_hop) | `…-features-self-links`, `…-features-graph-centrality` | 2/2 | 2/2 |
| q09 (cross_component) | `…-basics-map-mode`, `…-basics-combos` | 1/2 | 1/2 |
| q10 (cross_component) | `…-features-3d-view`, `…-basics-map-mode` | 1/2 | 1/2 |
| q11 (conflict) | `…-features-pdf-export`, `…-about-security`, `…-integrations-third-party-libraries` | 2/3 | 3/3 |
| q18 (multi_hop) | `…-about-deprecation-process`, `…-installing-upgrading` | 1/2 | 1/2 |
| **23 câu có gold** | | ≥1 gold: 23/23 · đủ mọi gold: 19/23 | ≥1 gold: 23/23 · đủ mọi gold: 20/23 |

(BM25 only, `k=6`, chunk: `fixed` 499 chunk / `heading` 808 chunk.)

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (dừng ngay bước 1) | 1 | `answer()` | judge: `sufficient=true` |
| q07 (nhiều bước) | 3 | `search(Degree Closeness Betweenness EigenCentra…)` → `open_page(graph-nexus-features-graph-centrality)` → `answer()` | judge: `sufficient=true` ở bước 3 |
| q02 | 2 | `open_page(graph-nexus-integrations-webgl)` → `answer()` | judge: `sufficient=true` ở bước 2 |
| (phải `follow_links`) | – | không xuất hiện trong q01–q12 đã chạy | – |
| q24 hoặc q25 | – | chưa chạy (hết hạn mức API) | – |

Trong 12 câu đã chạy (q01–q12): 9 câu dừng ở bước 1, q02 dừng ở bước 2, q07 ở bước 3.

Số liệu từ `out/benchmark.md`: flat 1.0 lời gọi / câu, 1057 token vào / 63 token ra; agentic 2.2 lời gọi / câu, 2328 token vào / 92 token ra (agentic mới có 12/25 câu).

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn) và kết quả kiểm tra trên trang gốc: …
  - Ví dụ trích từ `data/wiki/dependencies-security.md`: `CONFLICT: Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security] vs The PDF writer is built into Nexus and requires no extra dependencies [graph-nexus-features-pdf-export].`
  - Kiểm tra trên trang gốc: …
- Tổng quan build: 110 trang → 22 chủ đề, 16 trang gần trùng bị gộp, 15 dòng `CONFLICT:`.
- Chi phí index wiki (`out/index_costs.json`): 22 lời gọi, 33 314 token vào / 17 914 token ra, 89,4 s LLM, $0,2458 (giá placeholder, xem mục 7).

## 5. Knowledge graph

Tổng: **644 node / 2510 cạnh** (100 lời gọi LLM, 119 280 token vào / 25 449 token ra, 354,4 s, $0,493 giá placeholder).

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node `Page` / `Section` / `Symbol` / `Object` | 110 / 11 / 266 / 11 | deterministic |
| Node `Option` / `Feature` / `Method` / `Library` / `Value` / `Component` / `Event` / `Mode` | 71 / 52 / 30 / 29 / 25 / 21 / 12 / 6 | llm |
| `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 | deterministic |
| `CONFIGURED_BY` / `PART_OF` / `REQUIRES` / `DEFAULT_IS` | 130 / 127 / 79 / 35 | llm |
| `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `REPLACED_BY` / `IGNORES` | 8 / 7 / 6 / 5 | llm |
| `MENTIONED_IN` / `RELATED` | 499 / 372 | derived |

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
| closed_book | 22% | 0% | 3.95 | 1.0 | 41 / 84 | 0.0009 | 0 |
| flat | 56% | 93% | 5.98 | 1.0 | 1057 / 63 | 0.0027 | 0 |
| agentic (12/25 câu) | 67% | 89% | 14.42 | 2.2 | 2328 / 92 | 0.0026 | 0 |
| wiki / graph / hybrid | chưa chạy | | | | | | |

Accuracy theo loại câu:

| type | closed_book | flat | agentic (12/25) |
|---|---|---|---|
| aggregation (n=2) | 25% | 50% | 0% |
| conflict (n=1) | 0% | 0% | 100% |
| cross_component (n=3) | 33% | 67% | 100% |
| multi_hop (n=4) | 25% | 75% | 100% |
| single_hop (n=13) | 15% | 46% | 57% |
| unanswerable (n=2) | 50% | 100% | – |

> Trạng thái dữ liệu: closed_book 25/25, flat 25/25, agentic 12/25 (q01–q12), wiki/graph/hybrid 0/25. Benchmark dừng vì hết hạn mức miễn phí của Gemini (`gemini-3.5-flash-lite`: 500 request/ngày). Giá token trong cột cost là giá placeholder của repo (strong 2 / 10, fast 0.1 / 0.5 USD / 1M token), không phải giá Gemini. Cột agentic chỉ tính trên các câu đã chạy, nên chưa so sánh trực tiếp được với flat.

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng): …
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai: …
3. Điểm hoà vốn của wiki / graph (cách tính và kết quả): …
4. Kiểm tra tay 5 câu: đồng ý với judge …/5. Thiên lệch có thể có khi judge cùng model với generator: …

Giới hạn của kết quả (cỡ mẫu, số lần chạy, giá token có thật hay placeholder): …

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn … vì …"*

(3–5 câu, dựa trên số liệu ở mục 7.)
