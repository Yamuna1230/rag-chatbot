# Test report

Model: Groq / openai/gpt-oss-120b. Embeddings: sentence-transformers/all-MiniLM-L6-v2.

- Retrieval hit@1: 8/8
- Retrieval hit@k: 8/8
- Answers passing the automatic check: 12/12

| # | Type | Question | Expected | Actual | Auto check | Grounded? (verify by hand) |
|---|---|---|---|---|---|---|
| 1 | factual | Is there a cost to attend counselling at The Counselling Centre? | Free for registered students | The counselling services at the Centre are free for any currently registered student at Saint Mary’s. [1] | PASS |  |
| 2 | factual | What is the maximum amount of credits I can receive? | Up to 60 credit hours | Transferring students can receive up to 60 credit hours【1】. | PASS |  |
| 3 | factual | What is the rates for Xpass? | $61.88 per month | The monthly fee for an XPass is $61.88, and employees can pay by payroll deduction. The EPass program also offers an annual 12‑month XPass at a discounted rate equivalent to 9 months of the standard monthly cost【1】. | PASS |  |
| 4 | factual | Does the Student Health Clinic provide dental services? | No it does not | The Student Health Clinic does not provide dental services. [1] | PASS |  |
| 5 | paraphrased | What is the most a student tutor can charge each hour? | $15 per hour | The maximum a student tutor may charge is $15 per hour【1】. | PASS |  |
| 6 | paraphrased | How much do I pay for a sick note for my classes? | $10 | You pay a $10 fee for a sick note for academic purposes【1】. | PASS |  |
| 7 | paraphrased | What is the charge if I misplace my transit XPass? | $25 replacement fee | The replacement fee for a lost, stolen, or damaged XPass is $25, deducted from payroll【1】. | PASS |  |
| 8 | paraphrased | How long can a friend sleep over in my residence room? | Two consecutive nights with roommates' consent | A guest may stay in your residence room for up to two consecutive nights (with roommate consent). [1] | PASS |  |
| 9 | out-of-dataset | What is the capital of France? | Refusal | I could not find this information in the provided dataset. | PASS |  |
| 10 | out-of-dataset | What is the exact yearly residence fee for a single room? | Refusal | I could not find this information in the provided dataset. | PASS |  |
| 11 | out-of-dataset | What is the name of the university president? | Refusal | I could not find this information in the provided dataset. | PASS |  |
| 12 | out-of-dataset | What is the annual tuition fee for a Bachelor of Commerce? | Refusal | I could not find this information in the provided dataset. | PASS |  |
