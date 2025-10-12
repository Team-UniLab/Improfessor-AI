# PDF-to-Exam using Gemma-3
This project builds a **question generation pipeline** that turns long PDF documents into structured exam questions.

It uses **gemma-3-4b-it** for both **keyword/keyphrase extraction** and **question generation**, 
producing various question types such as **multiple-choice**, **short-answer**, and **essay**.

![Project framework](./app/framework.png)

---

## 🔧 Project Structure
```
project_root/
├── app/
│   ├── api/            # inference endpoints
│   ├── parser/         # PDF/text parser
│   ├── processor/      # prompt pipeline logic
│   ├── Dockerfile
│   └── requirements.txt
│
├── dataset/
│   ├── crawl/          # crawling wiki or pdf text
│   ├── extract/        # extracting keyword/keyphrase
│   └── generate.py     # question generation script (Llama-70B)
│
├── train/
│   ├── data/           # process training data
│   ├── results/        # training results
│   ├── reward.py       # reward logic (GRPO)
│   ├── train_sft.py    # SFT trainer
│   ├── train_dpo.py    # DPO trainer
│   └── train_grpo.py   # GRPO trainer
│
├── README.md
└── requirements.txt
```

---

## 🔍 Pipeline Overview
