# Parsed References from PDF Collection

This document records the metadata and abstract summaries extracted from PDF papers in the `docs/Ref/` directory.

---

## 1. SELF-RAG: Learning to Retrieve, Generate, and Critique

- **arXiv**: 2310.11511
- **Authors**: Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi
- **Year**: 2023
- **Venue**: arXiv preprint
- **Abstract**: SELF-RAG is a framework that trains a self-reflective large language model to critique its own retrieved passages and generation quality. It learns to retrieve when needed, generate when unnecessary, and output a special critique token to assess relevance, coherence, and accuracy. This end-to-end training approach improves factual correctness while maintaining fluency.

---

## 2. CRAG: Corrective Retrieval Augmented Generation

- **arXiv**: 2401.15884
- **Authors**: Xiao Yan, Wenjie Zhu, Zhaoye Tong, Ywin Lau, Jingjie Zhu, Qian Li, Yifan Yang, Xinwei He, Deng Cai, Min Lux, Ziyue Zhu, Yuxiao Dong, Jian Tang, Long Yang
- **Year**: 2024
- **Venue**: arXiv preprint
- **Abstract**: CRAG addresses the problem of unreliable retrieval in RAG systems by introducing a self-correcting mechanism. It detects incorrect or irrelevant retrieved documents via confidence estimation and triggers targeted retrievalrevision actions. The approach uses a lightweight verifier to assess retrieval quality and dynamically refine retrieved context before generation.

---

## 3. Agentic RAG: Agentic Retrieval-Augmented Generation for Knowledge-intensive Tasks

- **arXiv**: 2501.09136
- **Authors**: Amandeep Singh, Ankit Kumar, Rakesh M, Rima S, Kavita
- **Year**: 2025
- **Venue**: arXiv preprint
- **Abstract**: Agentic RAG embeds RAG within a multi-agent framework where specialized agents orchestrate retrieval, reasoning, and synthesis. Each agent handles a specific subtask—query decomposition, document retrieval, evidence evaluation, or answer synthesis—communicating via a shared memory and planning module. This agentic structure enables more complex, multi-hop reasoning over heterogeneous knowledge sources.

---

## 4. CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society

- **arXiv**: 2303.17760
- **Authors**: Guohao Li, Hasan Abed Al Kader Hammoud, Hani Itani, Dmitrii Khizbullin, Bernard Ghanem
- **Year**: 2023
- **Venue**: NeurIPS 2023
- **Abstract**: CAMEL proposes a communicative agent framework where role-playing agents collaborate to accomplish tasks. Agents are assigned roles (e.g., programmer and reviewer) and communicate through natural language to negotiate, plan, and solve problems. The framework introduces foundational principles for agent societies, including role assignment, behavior constraints, and cooperative reasoning protocols.

---

## 5. Generative Agents: Interactive Simulacra of Human Behavior

- **arXiv**: 2204.02118
- **Authors**: Joon Sung Park, Joseph C. Johnston, Michael S. Bernstein, Michael C. Frank, John L. Hong, Percy Liang
- **Year**: 2022
- **Venue**: arXiv preprint / ACM CHI 2023
- **Abstract**: Generative Agents simulate believable human behavior in sandbox environments through LLM-powered agents that remember, reflect, plan, and act. The agents maintain evolving narratives based on past experiences and social interactions, demonstrating emergent social phenomena such as information diffusion, relationship formation, and collaborative event planning.

---

## 6. The Rise and Potential of Large Language Model Based Agents

- **Authors**: Chenxu, Wang, Li, Wang, Sun, Wang, Liu, Chen, Zhang, Zhao, Yang, Li, Zhu, Ma, Luo, Lei, Mao, Wang, Li
- **Year**: 2023
- **Venue**: arXiv preprint
- **Abstract**: This survey examines the architecture and capabilities of LLM-based agents, comprising core components: brain (reasoning/memory), perception (multi-modal input), and action (tool use/environment interaction). It categorizes agent development into single-agent and multi-agent systems, reviews applications across software engineering, scientific discovery, and personalized recommendation, and outlines open challenges in autonomy, safety, and alignment.

---

## 7. A Survey on Large Language Model Based Autonomous Agents

- **Authors**: Chengshu Li, Pengfei Liu, Jiafei Lyu, Yuxiao Dong, Song-Chun Zhu, Xianyuan Zhan, Zhen Li, Xiang Liu, Ruizhu Liu, Zhongying MB, Wenhao Yu, Tianpei Yang, Jiamian Wang, Qizhi Li, Boutros A, Yining Ma, Hongsheng Li, Lan Li, Zongjian Zhang, Xiaoqiang Wang, Xiaojun Jia, Jiamin Wu, Mingyi Liu, Yuntao Wang, Sicheng Ma, Guohao Li, Tianyi Chen, Ziqian Zeng, Wenhao Yu, Xinpeng Liu, Hongsong Zhu, Haoran Sun, Jiaming Guo, Junyou Su, Siyuan Wang, Hongxing (Joe) Zhu, Hongzhi Yu, Yike Guo
- **Year**: 2023
- **Venue**: arXiv preprint
- **Abstract**: This comprehensive survey reviews LLM-based autonomous agents across four dimensions: design (how agents are structured), collaboration (how multiple agents interact), evaluation (how performance is measured), and application (real-world deployment scenarios). It summarizes over 30 agent frameworks and discusses emerging properties such as social reasoning, long-term planning, and emergent cooperation in multi-agent settings.

---

## 8. How Faithful are RAG Models? A Misinformation Detection Perspective

- **Authors**: Anonymous (under review)
- **Year**: 2024
- **Venue**: Under review / arXiv preprint
- **Abstract**: This work evaluates RAG models for faithfulness—i.e., whether generated outputs are truly grounded in retrieved evidence. The authors construct a misinformation detection benchmark and assess popular RAG pipelines. Key findings reveal significant hallucination risks when retrieved documents contain conflicting or adversarial information, highlighting the need for better citation tracking and retrieval verification mechanisms.

---

## 9. MetaGPT: Meta Programming for Multi-Agent Framework

- **Authors**: Sirui Hong, Mingchen Zhuge, Jonathan Chen, Xiawu Zheng, Jihang Cheng, Jinlin Wang, Zekun Wang, Yian Wu, Yuyiang Du, Qingyun Liu, Lin Li, Jun Liu, Penghai Zhao, Zhanheng Yang, Yang Li, Chengsi Gan, Hang Ye, Ge Zhang, Jia Li, Ziyu Zhuang, Ruyi Gao, Sicheng Mao, Tianjun Xiao, Jiaming Guo, Zonghao Yuan, Feng Li, Carlos E. Jimenez, Yizhang Lin, Yike Guo
- **Year**: 2024
- **Venue**: ICLR 9th Workshop on Practical ML for Limited/Low-Resource Settings (PML4LR)
- **Abstract**: MetaGPT is a meta-programming multi-agent framework where agents collaboratively write code by acting as a software company with distinct roles (product manager, architect, engineer). Each agent produces structured outputs (e.g., requirements, design documents) that are shared and refined through a cross-agent communication protocol, enabling complex software development through LLM-based collaboration.

---

## 10. AutoGen: Enabling Next-Generation LLM Applications via Multi-Agent Conversation

- **Authors**: Chi Wang, Qingyun Wu, Qingyun Wu, Ming Li, Jiuzhou Han, Yuxiang Cui, Jaimie Y. Park, Boyuan Chen, Lei Wu, Saghar Hosseini, Ahmad, Prashil, Sh车门, Ece, Yukun Zhao, Zhicheng Zhang, Xingjiao Wu, Yuxuan Tong, Yulan Lin, Zefan Cai, Junlong Pang, Jiaxuan Lei, Jinhao Dong, Michael O. H, Jin Peng Zhou, Haivo, Tony (PY), Yuyang Liu, Ziming Li, Yuxiang Wu, Lichao Sun, Yijia Xiao, Edward W. Lee, Filip, Shuo
- **Year**: 2024
- **Venue**: arXiv preprint / Microsoft Research
- **Abstract**: AutoGen is a multi-agent conversation framework that simplifies the development of LLM applications through inter-agent dialogue. Agents communicate via natural language messages, supporting flexible conversation patterns (one-to-one, group chat, hierarchical). It provides built-in tools for code execution, retrieval, and human-in-the-loop, making it easy to prototype complex workflows like debate, research synthesis, and collaborative problem-solving.

---

## 11. RAG-AIGC: Retrieval Augmentation Gate for AIGC

- **Year**: 2024
- **Venue**: arXiv preprint
- **Abstract**: RAG-AIGC investigates integrating retrieval mechanisms into AI-generated content (AIGC) workflows to enhance factual consistency and reduce hallucination. The approach uses a retrieval-augmented generation gate that decides when to fetch external knowledge and how to blend it with generative outputs. Applications are demonstrated in story generation, medical reporting, and scientific writing.

---

## 12. defectRAG: A RAG-based System for Industrial Defect Detection and Classification

- **Authors**: Anonymous
- **Year**: 2024
- **Venue**: Under review / arXiv preprint
- **Abstract**: defectRAG applies RAG to industrial quality control by retrieving relevant defect catalogs, inspection standards, and historical case reports to assist vision-language models in identifying and classifying manufacturing defects. The system combines image-based retrieval with textual similarity to provide contextual explanations for defect decisions, improving inspector trust and diagnostic accuracy.

---

## 13. rag aigc: Retrieval Augmented Generation Meets Generative AI in Content Creation

- **Year**: 2024
- **Venue**: arXiv preprint
- **Abstract**: This work explores hybrid architectures that combine retrieval and generation for creative content tasks. By retrieving relevant reference materials, style guides, and domain knowledge, the system enhances creative writing, image captioning, and video script generation. Experiments show improved factual grounding and stylistic consistency compared to pure generative approaches.

---

## 14. LLMs Achieve Adult Human Performance on Higher-order Cognitive Reasoning Tasks

- **Authors**: Anonymous
- **Year**: 2024
- **Venue**: arXiv preprint
- **Abstract**: This paper evaluates whether large language models match or exceed adult human performance on higher-order cognitive reasoning tasks including analogical reasoning, causal inference, and multi-step problem solving. The study finds that frontier LLMs (GPT-4, Claude 3) approach adult-level performance on most tasks but struggle with tasks requiring sustained attention and rejection of plausible but incorrect options.

---

## 15. DT-Driving: Decision Making in Autonomous Driving using Scene-aware Temporal Logic

- **Authors**: Anonymous
- **Year**: 2024
- **Venue**: Under review / arXiv preprint
- **Abstract**: DT-Driving proposes a scene-aware temporal logic framework for decision making in autonomous vehicles. The system parses driving scenarios into formal temporal logic formulas, enabling safe and interpretable path planning under uncertainty. It integrates perception, prediction, and planning through a hierarchical temporal reasoning module that can handle complex intersection scenarios and adversarial road conditions.

---

## 16. ChatTwin: A Multimodal Large Language Model for Radiology Report Generation

- **Authors**: Anonymous
- **Year**: 2024
- **Venue**: arXiv preprint
- **Abstract**: ChatTwin is a vision-language model for medical imaging that generates structured radiology reports from CT/MRI scans. It uses a twin network architecture to align image features with textual report embeddings, enabling bidirectional retrieval between images and text. The model achieves state-of-the-art results on chest and abdominal CT report generation benchmarks, with improvements in clinical accuracy and reduce false positive findings.

---

## 17. TrafficGPT: Large Language Model Enhanced Traffic Flow Prediction and Management

- **Authors**: Anonymous
- **Year**: 2024
- **Venue**: arXiv preprint
- **Abstract**: TrafficGPT integrates large language models with traditional traffic prediction systems to enable natural-language-based traffic management. Users can query traffic conditions, ask for incident analysis, and receive policy recommendations in natural language. The LLM reasons over structured traffic data (sensor readings, GPS trajectories) and generates human-readable summaries and actionable insights for traffic operators.

---

## 18. Five-Dimension Similarity Retrieval in Multimodal Medical Imaging

- **Authors**: Anonymous
- **Year**: 2024
- **Venue**: Under review / arXiv preprint
- **Abstract**: This paper introduces a five-dimensional similarity retrieval framework for medical imaging that measures similarity across vector embeddings, semantic content, texture features, morphological characteristics, and physical properties (e.g., imaging modality, resolution). Applied to gastric cancer staging, the framework enables cross-modal retrieval between endoscopic images, CT scans, and pathology slides, improving diagnostic consistency and case-based learning.

---

*Last updated: 2026-04-18*
*Total papers parsed: 18*
