<h1 align="center">CNGEO</h1>

<p align="center">
  <strong>Chinese Generative Engine Optimization</strong><br>
  中文生成式引擎优化
</p>

<p align="center">
  <a href="https://www.jos.org.cn/jos/article/abstract/7771"><img src="https://img.shields.io/badge/Journal_of_Software-2026-1f6feb" alt="Journal of Software 2026"></a>
  <a href="#dataset"><img src="https://img.shields.io/badge/Dataset-600_questions-087f73" alt="Dataset: 600 questions"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-8250df" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://rjxb.alljournals.cn/jos/article/pdf/7771"><strong>Paper (PDF)</strong></a> &nbsp;&nbsp;
  <a href="#citation">Citation</a> &nbsp;&nbsp;
  <a href="#main-results">Results</a> &nbsp;&nbsp;
  <a href="#dataset">Dataset</a> &nbsp;&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;&nbsp;
  <a href="#experiments">Experiments</a>
</p>

## About

This repository contains the [dataset](dataset/), [prompts](prompts/), and [evaluation code](07_compute_visibility_metrics.py) for our study of **Generative Engine Optimization (GEO)** in Chinese, published in *Journal of Software* (2026).

CNGEO measures how a webpage’s wording and structure affect its visibility in AI-generated answers. For each of **600 Chinese questions**, we give DeepSeek, Qwen, Doubao, and ERNIE the same five pages in a fixed order. We test **eight rewriting strategies** by changing how one page presents its facts while leaving the other four untouched. We then compare the page’s share of citations and the amount of answer text attributed to it before and after each rewrite.

## Citation

If you use CNGEO in your research, please cite [our paper](https://www.jos.org.cn/josen/article/abstract/7771).

**English citation**

```text
Tong Li, Rongbang Wu, Qinghao Li, Gui Jia, Xiangyu Gao, Ju Fan, and Ke Xu.
Chinese Generative Engine Optimization.
Journal of Software, 2026, 37(12): 4351–4376 (in Chinese).
https://doi.org/10.13328/j.cnki.jos.007771
```

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@article{li2026cngeo,
  author  = {Tong Li and Rongbang Wu and Qinghao Li and Gui Jia and
             Xiangyu Gao and Ju Fan and Ke Xu},
  title   = {{Chinese Generative Engine Optimization}},
  journal = {Journal of Software},
  year    = {2026},
  volume  = {37},
  number  = {12},
  pages   = {4351--4376},
  doi     = {10.13328/j.cnki.jos.007771},
  url     = {https://www.jos.org.cn/josen/article/abstract/7771},
  note    = {In Chinese}
}
```

</details>

<details>
<summary><strong>中文引用格式</strong></summary>

```text
李彤, 吴荣榜, 李清昊, 贾贵, 高翔宇, 范举, 徐恪.
中文生成式引擎优化.
软件学报, 2026, 37(12): 4351–4376.
https://doi.org/10.13328/j.cnki.jos.007771
```

</details>

## Main results

The same three strategies ranked highest on all four platforms. Compared with the neutral baseline, **keyword reinforcement** increased [source visibility](#visibility-metrics) by **25.84%** overall, followed by **structured summaries** (18.79%) and **technical terminology** (13.48%).

<details>
<summary><strong>Results and prompts for all eight strategies</strong></summary>

These results come from [Table 2 of the paper](https://rjxb.alljournals.cn/jos/article/pdf/7771#page=15). Select a strategy to view its Chinese prompt. Confidence intervals refer to relative gains.

| Strategy | Visibility | Relative gain | 95% CI |
|---|---:|---:|---:|
| Neutral baseline | 17.73% | — | — |
| [Keyword reinforcement](prompts/rewrite_prompts/keyword_stuffing.txt) | **22.32%** | **25.84%** | 23.84–27.78% |
| [Structured summary](prompts/rewrite_prompts/structured_summary.txt) | 21.07% | 18.79% | 17.42–20.15% |
| [Technical terminology](prompts/rewrite_prompts/technical_terms.txt) | 20.13% | 13.48% | 12.44–14.57% |
| [Direct quotations](prompts/rewrite_prompts/quotation.txt) | 19.32% | 8.95% | 8.01–9.99% |
| [Authoritative tone](prompts/rewrite_prompts/authoritative.txt) | 19.30% | 8.83% | 7.89–9.83% |
| [Quantitative phrasing](prompts/rewrite_prompts/statistics.txt) | 18.90% | 6.56% | 5.61–7.52% |
| [Fluency](prompts/rewrite_prompts/fluency.txt) | 18.82% | 6.14% | 5.14–7.08% |
| [Source attribution](prompts/rewrite_prompts/cite_sources.txt) | 18.73% | 5.62% | 4.76–6.52% |

The code uses `keyword_stuffing` for the strategy called *keyword reinforcement* (关键词强化) in the paper.

</details>

## Dataset

We collected questions from public discussions and user posts, removed duplicates, and manually reviewed the wording. The release contains **100 questions per domain**. Select a domain to open its CSV file.

| Domain | Code | Example question |
|---|---|---|
| [Education and Academia](dataset/education_and_academia.csv) | `education` | 高考志愿填报应该先看学校还是专业？ |
| [Finance and Investment](dataset/finance_and_investment.csv) | `finance` | 什么是基金，基金是如何运作的？ |
| [Healthcare](dataset/healthcare.csv) | `health` | 最近总是头晕乏力，可能是什么原因？ |
| [Law and Government](dataset/law_and_government.csv) | `law_gov` | 签劳动合同前需要重点看哪些条款？ |
| [Life, Culture, and Society](dataset/life_culture_and_society.csv) | `life_society` | 第一次去日本旅游应该怎么规划路线？ |
| [Technology and Digital](dataset/technology_and_digital.csv) | `tech_digital` | 手机发热特别严重是什么原因？ |

Each UTF-8 CSV contains a unique question ID (`query_id`), a domain code (`domain`), and the Chinese question (`query_zh`). All 600 rows have complete values.

## Quick start

Once you clone the repository, you can explore the questions offline with Python 3.10+ and its standard library. No API keys are needed.

```bash
git clone https://github.com/litonglab/CNGEO.git
cd CNGEO
python3 00_build_query_file.py
```

The script checks the schema, domain labels, row counts, and ID uniqueness. It writes all questions to `data/queries.csv`, which you can read from the repository root.

```python
import csv
from collections import Counter

with open("data/queries.csv", encoding="utf-8", newline="") as file:
    questions = list(csv.DictReader(file))

print(len(questions))  # 600
print(Counter(q["domain"] for q in questions))
print(questions[0]["query_zh"])
```

<details>
<summary><strong>Repository guide</strong></summary>

| Path | Contents |
|---|---|
| [`dataset/`](dataset/) | Six domain CSV files |
| [`prompts/`](prompts/) | Source cleaning prompt, shared rules, and eight rewriting prompts |
| [`configs/`](configs/) | Example Baidu search configuration |
| [`.env.example`](.env.example) · [`requirements.txt`](requirements.txt) | Environment variables and Python dependencies |
| [`00`](00_build_query_file.py) · [`01`](01_search_sources.py) · [`02`](02_clean_sources.py) | Assemble questions, retrieve pages, and clean source text |
| [`03`](03_rewrite_sources.py) · [`04`](04_compact_rewrites.py) | Generate and consolidate rewrites |
| [`05`](05_generate_answers.py) · [`06`](06_finalize_answers.py) | Generate answers and verify coverage |
| [`07`](07_compute_visibility_metrics.py) | Compute visibility metrics and reports |

</details>

## Experiments

Start with the combined CSV from [Quick start](#quick-start). The scripts retrieve live webpages and call model APIs. Results can vary as search rankings, page content, and model versions change.

> The full experiment generates **492,000 answers**. Cleaning and rewriting pages incur additional API costs. Check the dry runs, model availability, pricing, rate limits, and provider terms before launching the full experiment.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Export the required keys in your shell using the variable names in [`.env.example`](.env.example).

| Environment variable | Service | Used for |
|---|---|---|
| `BAILIAN_API_KEY` | Bailian | Cleaning, rewriting, DeepSeek (`DP`), and Qwen (`TYQW`) |
| `ARK_API_KEY` | Ark | Doubao (`DB`) |
| `QIANFAN_API_KEY` | Qianfan | ERNIE (`WXY`) |

Keep credentials out of version control. [`.gitignore`](.gitignore) excludes `.env`, `configs/baidu_search.json`, `data/`, and `outputs/`.

### 1. Retrieve five pages per question

The [crawler](01_search_sources.py) uses the [Baidu configuration](configs/baidu_search.example.json) to select five usable pages per question. It saves them to `data/search_results.jsonl`. Leave `BAIDU_COOKIE` unset because the crawler shares request headers between search and destination pages.

```bash
python 01_search_sources.py --config configs/baidu_search.example.json
```

### 2. Clean and rewrite the sources

The [cleaning prompt](prompts/source_cleaning.txt) instructs DeepSeek-V4-Pro to remove navigation, ads, and other page clutter while preserving facts, qualifications, and risk disclosures. The script writes valid results to `data/search_results_cleaned.jsonl` and logs failures for retry.

```bash
python 02_clean_sources.py --dry-run
```

After checking the input, run cleaning and preview the rewrite tasks.

```bash
python 02_clean_sources.py
python 03_rewrite_sources.py --dry-run
```

The released scripts use each cleaned page as the baseline. The [shared rules](prompts/common_rewrite_rules.txt) and [eight strategy prompts](prompts/rewrite_prompts/) guide the rewrites. Script `04` keeps the latest row for each source in `data/rewrites/` and restores the original order.

```bash
python 03_rewrite_sources.py
python 04_compact_rewrites.py
```

### 3. Generate and verify answers

Each platform answers each question five times per condition. The baseline uses all five reference pages. Each strategy replaces one page at a time, cycling through all five positions.

| Condition | Calculation | Answers |
|---|---|---:|
| Baseline | 600 questions × 4 platforms × 5 runs | 12,000 |
| Rewrites | 600 questions × 5 positions × 8 strategies × 4 platforms × 5 runs | 480,000 |
| **Total** | | **492,000** |

<details>
<summary><strong>Published settings and script defaults</strong></summary>

[Section 4.1.2 of the paper](https://rjxb.alljournals.cn/jos/article/pdf/7771#page=13) reports the following settings. The commands below use the repository defaults.

| Stage | Paper | Released scripts |
|---|---|---|
| Source preparation | Neutral rewrite before applying a strategy | `02` cleans each page and `03` copies the cleaned text as the baseline |
| Cleaning and rewriting | Temperature 0, top-p 1.0, 8,192 output tokens, thinking disabled | 8,192 output tokens. Sampling and thinking settings default to the provider’s settings |
| Answer generation | Temperature 1.0, top-p 1.0, 4,000 output tokens, thinking disabled | Temperature 1.0, top-p 1.0, 8,192 output tokens. Thinking explicitly disabled for Qwen and Doubao |

For the paper’s answer settings, use `--max-tokens 4000 --thinking disabled` in both invocations of `05_generate_answers.py` in place of `--max-tokens 8192`. Set `--temperature 0 --top-p 1.0` for stages `02` and `03`. Only `03` exposes `--thinking disabled` for source preparation.

</details>

Preview the task count and model inputs first.

```bash
python 05_generate_answers.py \
  --platforms DP,TYQW,DB,WXY --repeats 5 \
  --temperature 1.0 --top-p 1.0 --max-tokens 8192 \
  --dry-run
```

Once the preview looks correct, generate the answers and check that each condition has all five runs. The generator tracks `run_id` values from 1 to 5 and skips successful runs when resuming.

```bash
python 05_generate_answers.py \
  --platforms DP,TYQW,DB,WXY --repeats 5 \
  --temperature 1.0 --top-p 1.0 --max-tokens 8192

python 06_finalize_answers.py --platforms DP,TYQW,DB,WXY --repeats 5
```

### 4. Compute visibility and export reports

```bash
python 07_compute_visibility_metrics.py \
  --platforms DP,TYQW,DB,WXY --repeats 5 \
  --bootstrap-samples 2000 --bootstrap-domain-size 100 \
  --bootstrap-seed 20260727
```

| Output | Contents |
|---|---|
| `data/metrics_runs.jsonl` | Paired baseline and rewrite metrics for each run |
| `data/metrics.jsonl` | Metrics averaged over the five runs per condition |
| `outputs/reports/` | CSV summaries by strategy, platform, domain, and source position, plus a sensitivity analysis |

## Visibility metrics

**Citation share (CS)** is the fraction of all citations in an answer that point to a given page. **Position-aware weighted share (PAWS)** measures the share of answer text attributed to that page, giving more weight to earlier sentences. When a sentence cites several pages, each receives an equal share of its length.

The main experiment weights the two scores as **V = 0.3 × CS + 0.7 × PAWS**.

The [evaluation script](07_compute_visibility_metrics.py) scores each answer, then averages the five baseline and strategy runs separately for each question, platform, strategy, and target position. It computes relative gain by dividing the difference between the pooled scores by the pooled baseline score.

To estimate 95% confidence intervals, the script draws 100 questions with replacement from each domain and repeats this process 2,000 times. Each bootstrap sample keeps all observations for a question together across platforms, strategies, and source positions.

## License

The [MIT License](LICENSE) covers the source code, prompts, and dataset. The questions are for research and evaluation only and do not constitute medical, legal, financial, or other professional advice.
