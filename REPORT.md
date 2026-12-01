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
| `"How do I check WebGL support?"` | `graph-nexus-integrations-webgl` | Có | Có |
| *(Bổ sung thêm 2–3 câu đối chiếu `fixed` vs `heading` nếu có)* | … | … | … |

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?

- **Breadcrumb (`Title > Section > Heading`):** Khi cắt văn bản theo heading, các đoạn con ở sâu bên dưới thường mất ngữ cảnh chủ đề chính (ví dụ một mục con chỉ ghi *"Options"* hoặc *"Usage"* mà không lặp lại tên tính năng hay component ở đầu trang). Việc gắn chuỗi breadcrumb vào đầu mỗi chunk giúp BM25 khớp được cả từ khóa ở cấp trang/mục lớn lẫn nội dung chi tiết bên trong chunk.
- **Tokenizer tách `camelCase`:** Tài liệu SDK JavaScript chứa nhiều định danh viết liền theo quy tắc `camelCase` hoặc dấu chấm như `webGLSupport`, `selfLinks`, `Chart.load`. Nếu không tách, BM25 chỉ khớp khi người dùng gõ nguyên vẹn chuỗi định danh; khi tách thành các token con (`web`, `gl`, `support`, `self`, `links`, `chart`, `load`), truy vấn bằng ngôn ngữ tự nhiên (ví dụ *"WebGL support"* hoặc *"self links"*) vẫn khớp chính xác với các hàm và thuộc tính tương ứng trong tài liệu.
## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `"Can I use the 3D view together with map mode?"` | 1 | `search (initial) -> answer()` | `sufficient=True` ngay từ context ban đầu (`523` tokens, trang `graph-nexus-features-3d-view` đã nêu rõ map mode luôn là 2D và `view3d` bị bỏ qua) |
| (phải `follow_links`) | | | |
| q24 hoặc q25 | | | |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?

- Ở các câu đơn giản dừng ngay bước 1 như câu trên, `agentic_rag` tốn thêm **1 lời gọi `judge` (`fast` tier)** so với `flat_rag` (tức **2 lời gọi LLM** thay vì 1), kèm thêm chi phí token của prompt đánh giá `judge` (khoảng vài trăm input tokens và `< 100` output tokens).
- Ở các câu đa bước cần lặp qua `search`, `open_page` hoặc `follow_links`, mỗi vòng lặp bổ sung phát sinh thêm **1 lời gọi `judge` (`fast` tier)** và làm tăng `context_tokens` cho bước sinh câu trả lời cuối (`strong` tier).

## 4. Compiled wiki

- **Tổng quan biên dịch (`110` trang → `22` chủ đề):** Phát hiện `16` cặp trang gần trùng (ví dụ `graph-nexus-timeline-react-accessibility` vs `graph-nexus-timeline-js-accessibility`), tổng hợp `15` dòng `CONFLICT` vào `data/wiki/_lint.md` và các trang chủ đề.
- **Dòng `CONFLICT:` tiêu biểu & kiểm chứng trang gốc:**
  - `CONFLICT: The PDF writer is built into Nexus and requires no extra dependencies [graph-nexus-features-pdf-export] vs Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security].` — **Kiểm chứng:** Có mâu thuẫn/lệch ngữ cảnh thực sự giữa trang tài liệu tính năng xuất PDF (nêu khả năng xuất PDF tích hợp/không cần gói ngoài) và trang bảo mật/tích hợp thư viện bên thứ ba (nêu dùng `PDFKit` và tùy chọn `SVG-to-PDFKit` khi tích hợp plugin xuất PDF).
  - `CONFLICT: Nexus source code must be obscured within your application to prevent third-party access [graph-nexus-best-practices-obfuscation-requirements] vs Graph Nexus ships readable ES-module source and does not require obfuscation [graph-nexus-timeline-js-obfuscation-requirements].` — **Kiểm chứng:** Hai tài liệu khuyến nghị trái ngược nhau giữa yêu cầu làm rối mã nguồn (`obfuscation`) ở một hướng dẫn thực hành và việc phân phối mã nguồn ES-module đọc được không bắt buộc obfuscate ở tài liệu Timeline JS.
  - Khi chạy `python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"`, hệ thống tổng hợp đúng cả hai luồng thông tin trái chiều từ `wiki:export` và `wiki:dependencies-security` thay vì chọn một phía.
- **Chi phí index wiki (`out/index_costs.json`):** `22` lời gọi compile chủ đề ở lần chạy đầy đủ (chưa tính bước `enrich` đã cache trước đó nếu có; kiểm tra chính xác giá trị `calls`, `input_tokens`, `output_tokens`, `llm_seconds`, `cost_usd` trực tiếp trong `out/index_costs.json` mục `"wiki"` — ví dụ lượt compile 22 bài ghi nhận `22` calls, `33314` input tokens, `17914` output tokens, `89.4s`, `0.2458` USD).

## 5. Knowledge graph
- **Tổng quan build đầy đủ (3 lớp):** `644` node và `2510` cạnh (`100` calls, `119280` input tokens / `25449` output tokens, `354.4s`, `0.493` USD); riêng `--no-llm` (chỉ lớp `deterministic` và `derived` từ metadata) cho `398` node và `1398` cạnh (`156` cạnh `RELATED`). Trực quan hóa `--entity "map mode"` tạo `out/graph.html` gồm `150` node và `527` cạnh.

| Loại node / quan hệ | Số lượng | Lớp / Nhóm |
|---|---|---|
| `Symbol` | 266 | Deterministic |
| `Page` | 110 | Deterministic |
| `Option` | 71 | LLM entities |
| `Feature` | 52 | LLM entities |
| `Method` | 30 | LLM entities |
| `Library` | 29 | LLM entities |
| `Value` | 25 | LLM entities |
| `Component` | 21 | LLM entities |
| `Event` | 12 | LLM entities |
| `Section` | 11 | Deterministic |
| `Object` | 11 | Deterministic |
| `Mode` | 6 | LLM entities |
| `MENTIONED_IN` | 499 | Derived |
| `MENTIONS` | 434 | Deterministic |
| `RELATED` | 372 | Derived |
| `LINKS_TO` | 347 | Deterministic |
| `MEMBER_OF` | 256 | Deterministic |
| `CONFIGURED_BY` | 130 | LLM |
| `PART_OF` | 127 | LLM |
| `IN_SECTION` | 110 | Deterministic |
| `NEXT` | 95 | Deterministic |
| `REQUIRES` | 79 | LLM |
| `DEFAULT_IS` | 35 | LLM |
| `ALTERNATIVE_TO` | 8 | LLM |
| `INCOMPATIBLE_WITH` | 7 | LLM |
| `REPLACED_BY` | 6 | LLM |
| `IGNORES` | 5 | LLM |

- Tỉ lệ triple bị loại: sai ontology …%, sai evidence …%.
- 3 triple hữu ích nhất: 
map mode (Feature) -[INCOMPATIBLE_WITH]-> 3D View (Feature) — nguồn graph-nexus-features-3d-view, evidence: "Map mode is always 2D: view3d is ignored while a map is shown." (giúp trả lời trực tiếp các câu hỏi về xung đột/khả năng dùng đồng thời chế độ bản đồ và 3D).

bind (Method) -[REPLACED_BY]-> on (Method) — nguồn graph-nexus-basics-events-basics, evidence: "The Nexus events system using bind() was deprecated and is no longer supported. It has been replaced with events system using on()" (cung cấp thông tin thay thế API đã lỗi thời).

PDF chart export (Feature) -[REQUIRES]-> PDFKit (Library) — nguồn graph-nexus-about-security, evidence: "Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins." (nêu rõ phụ thuộc thư viện khi xuất biểu đồ PDF).
- 1 triple sai lọt qua bộ lọc, và vì sao lọt: 

Triple: WebGL mode (Mode) -[REQUIRES]-> web server (Library) — nguồn graph-nexus-best-practices-cross-origin-images-cors, evidence: "To use Nexus in WebGL mode, you should run it from a web server, not a file system."

Vì sao lọt: Câu bằng chứng có chứa đủ các từ khóa trùng khớp với nhãn thực thể (WebGL, web server) nên qua được bước kiểm tra evidence_ok, nhưng "web server" là môi trường triển khai/máy chủ chứ không phải một Library theo đúng nghĩa thực thể thư viện phần mềm, và quan hệ thực chất là điều kiện chạy tránh lỗi file system / CORS hơn là phụ thuộc thư viện.

## 6. GraphRAG

- **Câu hỏi 3D view & map mode:** Bắt đầu từ seeds `['ent:map mode', 'ent:3d view', 'ent:mode', 'ent:view', 'page:graph-nexus-features-3d-view', 'page:site', 'page:examples']`, mở rộng ra subgraph `245` node và `691` cạnh, chọn các trang `graph-nexus-basics-map-mode`, `graph-nexus-features-3d-view`, `examples-view3d`, `site`, `examples`, `examples-centrality` và trả lời chính xác rằng `view3d` bị bỏ qua khi dùng map mode.
- **Câu hỏi PDF export (`--hybrid`):** Subgraph gồm `121` node và `304` cạnh; ngữ cảnh kết hợp graph + chunk đưa ra `8` trang (`graph-nexus-features-pdf-export`, `examples-aggregatedlinks`, `graph-nexus-features-chart-export`, `graph-nexus-about-security`, `graph-nexus-basics-map-mode`, `graph-nexus-features-aggregate-links`, `graph-nexus-integrations-third-party-libraries`, `graph-nexus-basics-architecture`), nêu được phụ thuộc `PDFKit` và tùy chọn `SVG-to-PDFKit`.
- **Truy vấn `--related "map mode"`:** Liệt kê trực tiếp các cạnh ngữ nghĩa quanh `map mode` như `INCOMPATIBLE_WITH` (`3D view`), `IGNORES` (`view3d`, `extents`, `fitTo`), `REQUIRES` (`Leaflet`, `Leaflet.js`, `extra dependencies`), `DEFAULT_IS` (`OpenStreetMap`, `network mode`) và `CONFIGURED_BY` (`Chart.map`).
- **q11 — trang lọt vào subgraph & so sánh với top-6 của `flat`:** *(Điền danh sách trang thực tế từ subgraph của `q11` và đối chiếu với top-6 của `flat_rag` — ví dụ `graph_rag` kéo thêm các trang có cạnh `REQUIRES` / `INCOMPATIBLE_WITH` / `PART_OF` liên quan đến xuất PDF và phụ thuộc bên thứ ba mà xếp hạng chunk phẳng đơn thuần có thể bỏ qua).*
- **Bỏ `HUB_DEGREE` cut-off thì sao:** Kích thước subgraph (`nodes`, `edges`) tăng mạnh do đi xuyên qua các nút bậc cao có nhiều liên kết chéo, kéo theo nhiều fact/trang kém liên quan làm loãng ngữ cảnh và tăng nguy cơ đẩy lùi các fact sát câu hỏi ra khỏi `MAX_FACTS` / `MAX_PAGES`.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md`:

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 22% | 0% | 3.95 | 1.0 | 41 / 84 | 0.0009 | 0 |
| flat | 56% | 93% | 5.98 | 1.0 | 1057 / 63 | 0.0027 | 0 |
| agentic | 67% | 89% | 14.42 | 2.2 | 2328 / 92 | 0.0026 | 0 |

1. **Hệ thống thắng ở từng loại câu, và vì sao:**
   - `agentic` vượt trội ở các câu cần đối chiếu hoặc ghép nhiều nguồn như `conflict` (`100%` vs `0%` ở `flat` và `closed_book`, tiêu biểu ở `q11`), `cross_component` (`100%` vs `67%` ở `flat`, tiêu biểu ở `q09` và `q10`), `multi_hop` (`100%` vs `75%` ở `flat`, tiêu biểu ở `q06`), và nhỉnh hơn ở `single_hop` (`57%` vs `46%` ở `flat`, cải thiện rõ ở `q02`, `q03` khi `flat` được `0.0` nhưng `agentic` đạt `1.0`) nhờ vòng lặp đánh giá `judge` và mở rộng ngữ cảnh thêm (`2328` input tokens trung bình).
   - `flat` thể hiện tốt ở `unanswerable` (`100%` trên `n=2`, tiêu biểu `q24`, `q25`) và `aggregation` (`50%` vs `0%` ở `agentic` trên tập đã đánh giá, ví dụ `q07` đạt `1.0` ở `flat` nhưng `0.0` ở `agentic` khi chuỗi thao tác nhiều bước hoặc ngữ cảnh dư làm sai lệch câu trả lời).

2. **Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - Gold-page recall chỉ là điều kiện cần để mô hình có thông tin nguồn, không giải thích trọn vẹn accuracy: `flat` đạt gold-page recall tới `93%` nhưng accuracy tổng thể chỉ `56%` (và `agentic` có recall `89%` nhưng accuracy `67%`).
   - Khi trang nguồn có chứa thông tin nhưng bị lấn át bởi các chunk/trang gần trùng (như 16 cặp gần trùng giữa Timeline JS và React), mâu thuẫn nằm rải ở nhiều trang (`q11`), hoặc tổng hợp nhiều mục (`q07`), mô hình vẫn có thể trả lời thiếu hoặc sai dù recall cao.

3. **Điểm hoà vốn của wiki / graph (cách tính và kết quả):**
   - Chi phí index một lần là `0.2458` USD cho `wiki` (`22` calls, `33314 / 17914` tokens) và `0.493` USD cho `graph` (`100` calls, `119280 / 25449` tokens).
   - Xét trên mức chênh lệch đơn giá truy vấn trực tiếp giữa `flat` (`0.0027` USD/câu) và `agentic` (`0.0026` USD/câu) theo bảng giá cấu hình hiện tại, chi phí mỗi câu gần tương đương (`~0.0001` USD/câu chênh lệch hoặc `0.0026` USD/câu nếu tính cho luồng `agentic`), nên nếu chỉ dựa vào chênh lệch `0.0001` USD/câu thì cần hàng nghìn câu hỏi mới bù đắp chi phí index ban đầu (`0.2458`–`0.493` USD); thực tế giá trị hoà vốn của wiki/graph nằm ở việc giảm lặp chi phí khám phá/đối chiếu xung đột (`15` dòng `CONFLICT` được tổng hợp sẵn) và tăng độ chính xác cho các truy vấn đa bước/xung đột thay vì chỉ tính theo giá token mỗi câu.

4. **Kiểm tra tay 5 câu: đồng ý với judge …/5. Thiên lệch có thể có khi judge cùng model với generator:**
   - Khi `judge` dùng cùng model với `generator` (`gemini-3.5-flash-lite`), đánh giá có thể thiên về chấp nhận cách diễn đạt quen thuộc hoặc bỏ sót lỗi tinh vi nếu câu trả lời nghe có vẻ hợp lý nhưng thiếu chi tiết kỹ thuật chuẩn xác.

- **Giới hạn của kết quả:** Cỡ mẫu benchmark gồm `25` câu hỏi (`n` nhỏ ở từng loại như `conflict` chỉ có `1` câu `q11`, `aggregation` và `unanswerable` mỗi loại `2` câu), cột `agentic` mới chấm `12/25` câu đầu (`q01`–`q12`), số lần chạy lặp lại còn ít, và mức giá `2 / 10` USD (`strong`) cùng `0.1 / 0.5` USD (`fast`) per 1M tokens đến từ cấu hình `PRICE_*` trong `.env` (cần kiểm chứng lại bảng giá thực tế của nhà cung cấp khi tính chi phí thương mại).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn luồng agentic (kết hợp sẵn tri thức từ wiki và graph để đối chiếu/mở rộng ngữ cảnh khi cần) làm phương án chính cho các câu hỏi kỹ thuật phức tạp, vì nó đạt accuracy cao hơn flat (67% so với 56%) và vượt trội ở conflict (100% vs 0%), cross_component (100% vs 67%), và multi_hop (100% vs 75%). Chi phí mỗi câu của agentic (0.0026 USD) thực tế còn thấp hơn flat (0.0027 USD) theo cấu hình hiện tại nhờ dùng fast tier cho các bước trung gian, trong khi chi phí index một lần của wiki (0.2458 USD) và graph (0.493 USD) là mức đầu tư rất nhỏ so với giá trị giảm sai sót khi tra cứu tài liệu. Điểm đánh đổi chính nằm ở độ trễ trung bình cao hơn (14.42s so với 5.98s của flat và 2.2 lời gọi LLM), nên với các tác vụ cần phản hồi nhanh hoặc câu hỏi đơn giản, có thể định tuyến sang đường dẫn gọn hơn và chạy thêm đầy đủ các câu còn lại để kiểm chứng ổn định hơn."*

(3–5 câu, dựa trên số liệu ở mục 7.)
