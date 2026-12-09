# Held-out set notes

Grades were set by reading each resume against each job description, before any model was run on this set. Unlisted pairs are 0.

## Resumes

- `h01_payments_ledger_backend`: Senior Python backend engineer in payments (FastAPI, Django, PostgreSQL, EKS, Kafka); relevant material recent and at the top.
- `h02_sre_multiregion_saas`: Hands-on SRE running multi-region EKS with Terraform, GitHub Actions, Helm and Prometheus; skills block at the top.
- `h03_nlp_llm_support_ml`: NLP ML engineer fine-tuning LLMs with LoRA and building RAG for a helpdesk product; publication and open source.
- `h04_long_streaming_data_platform`: Long. Senior data engineer (Spark Streaming, Kafka, Airflow, Snowflake, dbt), skills at the top, BI developer start.
- `h05_long_dtc_beauty_growth`: Long. DTC skincare growth marketing manager owning paid, lifecycle and SEO, managing a team and agencies.
- `h06_react_design_system_lead`: React/TypeScript engineer who owns a Tailwind/Radix design system, Next.js, accessibility, GraphQL.
- `h07_vue_nuxt_frontend`: Near miss: five years of Vue 3/Nuxt/TypeScript; React only in an earlier two-year agency job. Short, no summary.
- `h08_rails_billing_staff`: Near miss: staff-level billing/payments backend engineer, but Ruby on Rails on GCP with only Python scripting.
- `h09_long_auditor_to_data_engineer`: Long. Career changer: auditor, then financial analyst, then about two years as a data engineer (Airflow, dbt, Snowflake).
- `h10_long_ai_pm_former_nlp_engineer`: Long. Now an AI product manager; five years of hands-on NLP engineering (BERT, XLM-R, FAISS) are in the middle.
- `h11_long_platform_director_ex_sre`: Long. Platform director now; the hands-on SRE work (Kubernetes, Terraform, Prometheus) is in 2014–2020, near the end.
- `h12_vision_mle_moving_to_text`: Near miss: production computer-vision ML engineer with under a year of text-embedding work, which is recent.
- `h13_long_agency_lead_react_middle`: Long. Agency technical lead doing Node back ends now; React/TypeScript/Next.js product work sits in the middle (2019–2022).
- `h14_mid_fastapi_logistics`: Level near miss: about four years of FastAPI/Django/PostgreSQL/Celery, on ECS, with no Kubernetes and no lead experience.
- `h15_long_journalist_to_growth`: Long. Career changer: reporter, then content/SEO marketer, then about two years of small-budget paid social at a DTC brand.
- `h16_long_restaurant_gm`: Long. Unrelated field: restaurant general manager (P&L, hiring, operations).
- `h17_fmcg_brand_manager`: Near miss for marketing: FMCG brand manager doing trade, TV and in-store work; digital only through agency briefs.
- `h18_long_supply_chain_planner`: Long. Unrelated field: demand and supply planner (SAP, S&OP, Power BI, Excel).

## Non-zero grades

### backend_python
- `h01_payments_ledger_backend` = 3: eight years of Python, FastAPI and Django on PostgreSQL, EKS/AWS, Celery/Kafka, payments, mentoring and on-call; covers every requirement.
- `h14_mid_fastapi_logistics` = 2: the right stack (FastAPI, Django, PostgreSQL, Celery, AWS) but about four years in, no Kubernetes, and no design-lead or mentoring work yet.
- `h02_sre_multiregion_saas` = 1: Python only for ops tooling; a strong infra background but no API or service development.
- `h03_nlp_llm_support_ml` = 1: Python and FastAPI only for serving models; not a backend engineer.
- `h04_long_streaming_data_platform` = 1: strong Python and SQL plus one small FastAPI service; a data engineer, not an API owner.
- `h08_rails_billing_staff` = 1: a strong payments backend engineer at the right level, but in Rails rather than Python and on GCP rather than AWS.
- `h13_long_agency_lead_react_middle` = 1: designs Node/NestJS APIs at an agency; backend exposure but no Python and no high-throughput systems.

### data_engineer
- `h04_long_streaming_data_platform` = 3: nine-plus years of data engineering, with hands-on Spark (batch and streaming), Kafka, Airflow, Snowflake and dbt at billions of events a day.
- `h09_long_auditor_to_data_engineer` = 2: Airflow, dbt, Snowflake and strong SQL/Python, but only about two years as a data engineer, light Spark and no streaming.

### devops_sre
- `h02_sre_multiregion_saas` = 3: current SRE running multi-region EKS with Terraform, GitHub Actions, Helm, Prometheus/Grafana, incident command and a Linux base.
- `h11_long_platform_director_ex_sre` = 2: six years of exactly this SRE work, but it ended in 2020; since then a manager and director, so stale hands-on and a level mismatch.
- `h01_payments_ledger_backend` = 1: a backend engineer who migrated services to EKS with Helm and built SLO dashboards; infra exposure, not an SRE.

### frontend_react
- `h06_react_design_system_lead` = 3: five years of React/TypeScript, Next.js, owns a Tailwind design system, accessibility practice and GraphQL.
- `h07_vue_nuxt_frontend` = 2: strong TypeScript, SSR (Nuxt), CSS and a Tailwind component library, but only about two years of React, and that was earlier.
- `h13_long_agency_lead_react_middle` = 2: about four years of production React/TypeScript and Next.js, but it ended in 2022; current role is mostly Node and leading, and no design-system ownership.

### marketing_manager
- `h05_long_dtc_beauty_growth` = 3: ten years in e-commerce marketing, owns a large paid budget across Google, Meta and TikTok, lifecycle and SEO, and manages a team and agencies in DTC skincare.
- `h15_long_journalist_to_growth` = 2: seven years of digital marketing with strong SEO, email and writing, and manages freelancers and an agency; paid social is only about two years at a small budget, with search left to the agency.
- `h17_fmcg_brand_manager` = 1: manages budgets and agencies, but in traditional and trade marketing; no hands-on paid search or social, SEO, email or analytics.

### ml_engineer
- `h03_nlp_llm_support_ml` = 3: six years of NLP engineering: LLM fine-tuning, RAG, evaluation harnesses, vLLM on Kubernetes with MLflow, plus a publication.
- `h10_long_ai_pm_former_nlp_engineer` = 2: five years of hands-on transformer NLP with deployment and a publication, but none hands-on since 2022 and no LLM fine-tuning or RAG engineering.
- `h12_vision_mle_moving_to_text` = 2: a strong production ML engineer (PyTorch, Kubernetes, MLflow), but mostly computer vision; NLP is under a year of embedding and retrieval work.
