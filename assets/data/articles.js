const articles = [
  {
    "title": "Mechanistic Interpretability: Looking Inside an LLM",
    "url": "https://www.linkedin.com/pulse/mechanistic-interpretability-looking-inside-llm-fahim-ahamed-4uhwc",
    "image": "/assets/article-thumbnails/light/mechanistic-interpretability-looking-inside-an-llm.webp",
    "category": "Explainable AI",
    "featured": 6
  },
  {
    "title": "AI Evals: Are You Measuring What You Think You Are?",
    "url": "https://www.linkedin.com/pulse/ai-evals-you-measuring-what-think-fahim-ahamed-jwrtc",
    "image": "/assets/article-thumbnails/light/ai-evals-are-you-measuring-what-you-think-you-are.webp",
    "category": "AI Engineering"
  },
  {
    "title": "What a Reranker Fixes That Vector Search Can't",
    "url": "https://www.linkedin.com/pulse/what-reranker-fixes-vector-search-cant-fahim-ahamed-j2uac",
    "image": "/assets/article-thumbnails/light/what-a-reranker-fixes-that-vector-search-can-t.webp",
    "category": "AI Engineering"
  },
  {
    "title": "Is Your RAG Failing at Retrieval or Generation?",
    "url": "https://www.linkedin.com/pulse/your-rag-failing-retrieval-generation-fahim-ahamed-pbgje",
    "image": "/assets/article-thumbnails/light/is-your-rag-failing-at-retrieval-or-generation.webp",
    "category": "AI Engineering",
    "featured": 1
  },
  {
    "title": "The Number Behind Every Tech Layoff Was Broken the Whole Time",
    "url": "https://www.linkedin.com/pulse/number-behind-every-tech-layoff-broken-whole-time-fahim-ahamed-uzjae",
    "image": "/assets/article-thumbnails/light/the-number-behind-every-tech-layoff-was-broken-the-whole-time.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Why \"Thinking Mode\" Doesn't Fix AI Hallucinations",
    "url": "https://www.linkedin.com/pulse/why-thinking-mode-doesnt-fix-ai-hallucinations-fahim-ahamed-h9j4e",
    "image": "/assets/article-thumbnails/light/why-thinking-mode-doesnt-fix-ai-hallucinations.webp",
    "category": "Generative AI"
  },
  {
    "title": "Bagging, Boosting, Stacking: Why Each One Works",
    "url": "https://www.linkedin.com/pulse/bagging-boosting-stacking-why-each-one-works-fahim-ahamed-xo85e",
    "image": "/assets/article-thumbnails/light/bagging-boosting-stacking-why-each-one-works.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Four Ways to Fix Class Imbalance. You've Probably Only Tried One.",
    "url": "https://www.linkedin.com/pulse/four-ways-fix-class-imbalance-youve-probably-only-tried-fahim-ahamed-f6eye",
    "image": "/assets/article-thumbnails/light/four-ways-to-fix-class-imbalance.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Your Anonymized Data Probably Isn't",
    "url": "https://www.linkedin.com/pulse/your-anonymized-data-probably-isnt-fahim-ahamed-oshye",
    "image": "/assets/article-thumbnails/light/your-anonymized-data-probably-isnt.webp",
    "category": "Data Science",
    "featured": 3
  },
  {
    "title": "Your Cross-Validation Is Lying to You",
    "url": "https://www.linkedin.com/pulse/your-cross-validation-lying-you-fahim-ahamed-nhsre",
    "image": "/assets/article-thumbnails/light/your-cross-validation-is-lying-to-you.webp",
    "category": "Machine Learning",
    "featured": 4
  },
  {
    "title": "Why Smart People Still Get Fooled by AI",
    "url": "https://www.linkedin.com/pulse/why-smart-people-still-get-fooled-ai-fahim-ahamed-fadue/",
    "image": "/assets/article-thumbnails/light/why-smart-people-still-get-fooled-by-ai.webp",
    "category": "Responsible AI",
    "featured": 2
  },
  {
    "title": "JEPA Explained: Predicting Representations, Not Pixels",
    "url": "https://www.linkedin.com/pulse/jepa-explained-predicting-representations-pixels-fahim-ahamed-trlif/",
    "image": "/assets/article-thumbnails/light/jepa-explained-predicting-representations-not-pixels.webp",
    "category": "Deep Learning",
    "featured": 5
  },
  {
    "title": "Your XAI Tools Are Both Right. Here's Why They Disagree",
    "url": "https://www.linkedin.com/pulse/your-xai-tools-both-right-heres-why-disagree-fahim-ahamed-18yoe",
    "image": "/assets/article-thumbnails/light/your-xai-tools-are-both-right-here-s-why-they-disagree.webp",
    "category": "Explainable AI"
  },
  {
    "title": "Backpropagation Explained: How Neural Networks Actually Learn",
    "url": "https://www.linkedin.com/pulse/backpropagation-explained-how-neural-networks-actually-fahim-ahamed-xdwie",
    "image": "/assets/article-thumbnails/light/backpropagation-explained-how-neural-networks-actually-learn.webp",
    "category": "Deep Learning"
  },
  {
    "title": "Can We Really Trust a p-Value Below 0.05?",
    "url": "https://www.linkedin.com/pulse/can-we-really-trust-p-value-below-005-fahim-ahamed-6efdc",
    "image": "/assets/article-thumbnails/light/can-we-really-trust-a-p-value-below-0-05.webp",
    "category": "Data Science"
  },
  {
    "title": "The Real Limits of Artificial Intelligence in 2025",
    "url": "https://www.linkedin.com/pulse/real-limits-artificial-intelligence-2025-fahim-ahamed-plh3e",
    "image": "/assets/article-thumbnails/light/the-real-limits-of-artificial-intelligence-in-2025.webp",
    "category": "Responsible AI"
  },
  {
    "title": "It Takes Only 250 Bad Examples to Fool a Giant AI",
    "url": "https://www.linkedin.com/pulse/takes-only-250-bad-examples-fool-giant-ai-fahim-ahamed-va7ke",
    "image": "/assets/article-thumbnails/light/it-takes-only-250-bad-examples-to-fool-a-giant-ai.webp",
    "category": "Generative AI"
  },
  {
    "title": "The Age of AI Slop: How the Internet Is Losing Its Soul",
    "url": "https://www.linkedin.com/pulse/age-ai-slop-how-internet-losing-its-soul-fahim-ahamed-ty0ye",
    "image": "/assets/article-thumbnails/light/the-age-of-ai-slop-how-the-internet-is-losing-its-soul.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Why AI Can't Replace Humans Yet",
    "url": "https://www.linkedin.com/pulse/why-ai-cant-replace-humans-yet-fahim-ahamed-hcd1e",
    "image": "/assets/article-thumbnails/light/why-ai-can-t-replace-humans-yet.webp",
    "category": "Responsible AI"
  },
  {
    "title": "AI Hype or AI Bubble? What's Really Going On",
    "url": "https://www.linkedin.com/pulse/ai-hype-bubble-whats-really-going-fahim-ahamed-syzqe",
    "image": "/assets/article-thumbnails/light/ai-hype-or-ai-bubble-what-s-really-going-on.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Data Science vs Statistics: A 50-Year Evolution Explained",
    "url": "https://www.linkedin.com/pulse/data-science-vs-statistics-50-year-evolution-explained-fahim-ahamed-dwtte",
    "image": "/assets/article-thumbnails/light/data-science-vs-statistics-a-50-year-evolution-explained.webp",
    "category": "Data Science"
  },
  {
    "title": "Cognitive Offloading: The Hidden Risk of Everyday AI Use",
    "url": "https://www.linkedin.com/pulse/cognitive-offloading-hidden-risk-everyday-ai-use-fahim-ahamed-vdgee",
    "image": "/assets/article-thumbnails/light/cognitive-offloading-the-hidden-risk-of-everyday-ai-use.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Why AI Needs Strong Guardrails to Protect Vulnerable Users",
    "url": "https://www.linkedin.com/pulse/why-ai-needs-strong-guardrails-protect-vulnerable-users-fahim-ahamed-a3dpe",
    "image": "/assets/article-thumbnails/light/why-ai-needs-strong-guardrails-to-protect-vulnerable-users.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Garbage In, Bias Out: How Poor Data Quality Fuels AI Bias",
    "url": "https://www.linkedin.com/pulse/garbage-bias-out-how-poor-data-quality-fuels-ai-fahim-ahamed-84vre",
    "image": "/assets/article-thumbnails/light/garbage-in-bias-out-how-poor-data-quality-fuels-ai-bias.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Data Science vs Decision Science: Two Sides of the Same Coin",
    "url": "https://www.linkedin.com/pulse/data-science-vs-decision-two-sides-same-coin-fahim-ahamed-dtoke",
    "image": "/assets/article-thumbnails/light/data-science-vs-decision-science-two-sides-of-the-same-coin.webp",
    "category": "Data Science"
  },
  {
    "title": "MCAR vs MAR vs MNAR: Why Missing Isn't All the Same in Datasets",
    "url": "https://www.linkedin.com/pulse/mcar-vs-mar-mnar-why-missing-isnt-all-same-datasets-fahim-ahamed-alxee",
    "image": "/assets/article-thumbnails/light/mcar-vs-mar-vs-mnar-why-missing-isn-t-all-the-same-in-datasets.webp",
    "category": "Data Science"
  },
  {
    "title": "Model-Centric AI vs Data-Centric AI: Where Should You Focus First?",
    "url": "https://www.linkedin.com/pulse/model-centric-ai-vs-data-centric-where-should-you-focus-fahim-ahamed-to6se",
    "image": "/assets/article-thumbnails/light/model-centric-ai-vs-data-centric-ai-where-should-you-focus-first.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Mind the Gaps: Core Assumptions Behind Popular ML Algorithms",
    "url": "https://www.linkedin.com/pulse/mind-gaps-core-assumptions-behind-popular-ml-fahim-ahamed-5riqf",
    "image": "/assets/article-thumbnails/light/mind-the-gaps-core-assumptions-behind-popular-ml-algorithms.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Simulations in Data Science: Turning Uncertainty into Insight",
    "url": "https://www.linkedin.com/pulse/simulations-data-science-turning-uncertainty-insight-fahim-ahamed-gbb0e",
    "image": "/assets/article-thumbnails/light/simulations-in-data-science-turning-uncertainty-into-insight.webp",
    "category": "Data Science"
  },
  {
    "title": "Context Rot in LLMs: Why Bigger Isn't Always Better",
    "url": "https://www.linkedin.com/pulse/context-rot-llms-why-bigger-isnt-always-better-fahim-ahamed-xvxre",
    "image": "/assets/article-thumbnails/light/context-rot-in-llms-why-bigger-isn-t-always-better.webp",
    "category": "AI Engineering"
  },
  {
    "title": "Graph Theory and Data Science: Connecting the Dots for Smarter Analytics",
    "url": "https://www.linkedin.com/pulse/graph-theory-data-science-connecting-dots-smarter-analytics-ahamed-cfxmf",
    "image": "/assets/article-thumbnails/light/graph-theory-and-data-science-connecting-the-dots-for-smarter-analytics.webp",
    "category": "Data Science"
  },
  {
    "title": "Sampling Strategies That Turn Raw Data Into Reliable, Bias-Free Insights for Decision Makers",
    "url": "https://www.linkedin.com/pulse/sampling-strategies-turn-raw-data-reliable-bias-free-insights-ahamed-oad4e",
    "image": "/assets/article-thumbnails/light/sampling-strategies-that-turn-raw-data-into-reliable-bias-free-insights-for-decision-maker.webp",
    "category": "Data Science"
  },
  {
    "title": "Analytics Engineering vs Data Science: Are the Lines Blurring?",
    "url": "https://www.linkedin.com/pulse/analytics-engineering-vs-data-science-lines-blurring-fahim-ahamed-fftof",
    "image": "/assets/article-thumbnails/light/analytics-engineering-vs-data-science-are-the-lines-blurring.webp",
    "category": "Data Science"
  },
  {
    "title": "Context Engineering: The Craft of Feeding LLMs the Right Stuff",
    "url": "https://www.linkedin.com/pulse/context-engineering-craft-feeding-large-language-models-fahim-ahamed-gfgje",
    "image": "/assets/article-thumbnails/light/context-engineering-the-craft-of-feeding-large-language-models-the-right-stuff.webp",
    "category": "AI Engineering"
  },
  {
    "title": "From Deep Blue to Chain-of-Thought: How Machines Slowly Learned to Reason",
    "url": "https://www.linkedin.com/pulse/from-deep-blue-chain-of-thought-how-machines-slowly-learned-ahamed-60nqe",
    "image": "/assets/article-thumbnails/light/from-deep-blue-to-chain-of-thought-how-machines-slowly-learned-to-reason.webp",
    "category": "Generative AI"
  },
  {
    "title": "AI Under Watch: Real-World Threats and the Safeguards We Need",
    "url": "https://www.linkedin.com/pulse/ai-under-watch-real-world-threats-safeguards-we-need-fahim-ahamed-465le",
    "image": "/assets/article-thumbnails/light/ai-under-watch-real-world-threats-and-the-safeguards-we-need.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Inside Embeddings: The Hidden Language of Machines",
    "url": "https://www.linkedin.com/pulse/inside-embeddings-hidden-language-machines-fahim-ahamed-bfose",
    "image": "/assets/article-thumbnails/light/inside-embeddings-the-hidden-language-of-machines.webp",
    "category": "Deep Learning"
  },
  {
    "title": "AI Reasoning: Smart Leap or Fancy Pattern Match?",
    "url": "https://www.linkedin.com/pulse/ai-reasoning-smart-leap-fancy-pattern-match-fahim-ahamed-z9aje",
    "image": "/assets/article-thumbnails/light/ai-reasoning-smart-leap-or-fancy-pattern-match.webp",
    "category": "Generative AI"
  },
  {
    "title": "Why GRPO Is Reshaping How We Align Large Language Models",
    "url": "https://www.linkedin.com/pulse/why-grpo-reshaping-how-we-align-large-language-models-fahim-ahamed-hlfre",
    "image": "/assets/article-thumbnails/light/why-grpo-is-reshaping-how-we-align-large-language-models.webp",
    "category": "Generative AI"
  },
  {
    "title": "The Hidden Impact of Data Granularity in Analytics and ML",
    "url": "https://www.linkedin.com/pulse/hidden-impact-data-granularity-analytics-ml-fahim-ahamed-8tc9e",
    "image": "/assets/article-thumbnails/light/the-hidden-impact-of-data-granularity-in-analytics-and-ml.webp",
    "category": "Data Science"
  },
  {
    "title": "The Alignment Tax: What We Lose When We Make AI Safer",
    "url": "https://www.linkedin.com/pulse/alignment-tax-what-we-lose-when-make-ai-safer-fahim-ahamed-c9qie",
    "image": "/assets/article-thumbnails/light/the-alignment-tax-what-we-lose-when-we-make-ai-safer.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Why Recommendation Systems Fail New Users: The Cold Start Problem",
    "url": "https://www.linkedin.com/pulse/why-recommendation-systems-fail-new-users-cold-start-problem-ahamed-8dxre",
    "image": "/assets/article-thumbnails/light/why-recommendation-systems-fail-new-users-the-cold-start-problem.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Self-Adapting AI: Understanding the SEAL Framework",
    "url": "https://www.linkedin.com/pulse/self-adapting-ai-understanding-seal-framework-fahim-ahamed-9oede",
    "image": "/assets/article-thumbnails/light/self-adapting-ai-understanding-the-seal-framework.webp",
    "category": "Generative AI"
  },
  {
    "title": "Data Valuation: How Much Is Your Data Actually Worth?",
    "url": "https://www.linkedin.com/pulse/data-valuation-how-much-your-actually-worth-fahim-ahamed-7ruvf",
    "image": "/assets/article-thumbnails/light/data-valuation-how-much-is-your-data-actually-worth.webp",
    "category": "Data Science"
  },
  {
    "title": "The Dangerous Side of Statistics: When Numbers Lie",
    "url": "https://www.linkedin.com/pulse/dangerous-side-statistics-when-numbers-lie-fahim-ahamed-5e1xe",
    "image": "/assets/article-thumbnails/light/the-dangerous-side-of-statistics-when-numbers-lie.webp",
    "category": "Data Science"
  },
  {
    "title": "Turning Raw Logs into Strategy: The Full Spectrum of Data Analytics",
    "url": "https://www.linkedin.com/pulse/turning-raw-logs-strategy-full-spectrum-data-analytics-fahim-ahamed-tuqge",
    "image": "/assets/article-thumbnails/light/turning-raw-logs-into-strategy-the-full-spectrum-of-data-analytics.webp",
    "category": "Data Science"
  },
  {
    "title": "Recommendation Systems: From Fundamentals to Frontier",
    "url": "https://www.linkedin.com/pulse/recommendation-systems-from-fundamentals-frontier-fahim-ahamed-xmnhe",
    "image": "/assets/article-thumbnails/light/recommendation-systems-from-fundamentals-to-frontier.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Distributions in Data Science: Why They Matter More Than You Think",
    "url": "https://www.linkedin.com/pulse/distributions-data-science-why-matter-more-than-you-think-ahamed-0gd9e",
    "image": "/assets/article-thumbnails/light/distributions-in-data-science-why-they-matter-more-than-you-think.webp",
    "category": "Data Science"
  },
  {
    "title": "Why Randomness in Machine Learning Isn't Really Random",
    "url": "https://www.linkedin.com/pulse/why-randomness-machine-learning-isnt-really-random-fahim-ahamed-pqbpe",
    "image": "/assets/article-thumbnails/light/why-randomness-in-machine-learning-isn-t-really-random.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Bias-Variance Tradeoff: Why Simpler Models Sometimes Win",
    "url": "https://www.linkedin.com/pulse/bias-variance-tradeoff-why-simpler-models-sometimes-win-fahim-ahamed-hkine",
    "image": "/assets/article-thumbnails/light/bias-variance-tradeoff-why-simpler-models-sometimes-win.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Outliers in Data: Keep or Remove?",
    "url": "https://www.linkedin.com/pulse/outliers-data-keep-remove-fahim-ahamed-satqe",
    "image": "/assets/article-thumbnails/light/outliers-in-data-keep-or-remove.webp",
    "category": "Data Science"
  },
  {
    "title": "Avoiding Time Travel in Machine Learning",
    "url": "https://www.linkedin.com/pulse/avoiding-time-travel-machine-learning-fahim-ahamed-8node",
    "image": "/assets/article-thumbnails/light/avoiding-time-travel-in-machine-learning.webp",
    "category": "Machine Learning"
  },
  {
    "title": "What Makes a Dataset Good for Machine Learning?",
    "url": "https://www.linkedin.com/pulse/what-makes-dataset-good-machine-learning-fahim-ahamed-jht0e",
    "image": "/assets/article-thumbnails/light/what-makes-a-dataset-good-for-machine-learning.webp",
    "category": "Data Science"
  },
  {
    "title": "Train-Serving Skew: The Mismatch That Breaks Real-World Models",
    "url": "https://www.linkedin.com/pulse/train-serving-skew-mismatch-breaks-real-world-models-fahim-ahamed-hhole",
    "image": "/assets/article-thumbnails/light/train-serving-skew-the-mismatch-that-breaks-real-world-models.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Data Cascades: How Small Data Mistakes Turn into Big Machine Learning Failures",
    "url": "https://www.linkedin.com/pulse/data-cascades-how-small-mistakes-turn-big-machine-learning-ahamed-favqe",
    "image": "/assets/article-thumbnails/light/data-cascades-how-small-data-mistakes-turn-into-big-machine-learning-failures.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Inside the Mind of AI: Reward Hacking, Scheming, and Transparency",
    "url": "https://www.linkedin.com/pulse/inside-mind-ai-reward-hacking-scheming-transparency-fahim-ahamed-vbute",
    "image": "/assets/article-thumbnails/light/inside-the-mind-of-ai-reward-hacking-scheming-and-transparency.webp",
    "category": "Explainable AI"
  },
  {
    "title": "Semantic Compression in AI: Learning More by Storing Less",
    "url": "https://www.linkedin.com/pulse/semantic-compression-ai-learning-more-storing-less-fahim-ahamed-xxuwe",
    "image": "/assets/article-thumbnails/light/semantic-compression-in-ai-learning-more-by-storing-less.webp",
    "category": "Generative AI"
  },
  {
    "title": "Absolute Zero: A Self-Taught AI That Learns Reasoning from Scratch",
    "url": "https://www.linkedin.com/pulse/absolute-zero-self-taught-ai-learns-reasoning-from-scratch-ahamed-pktse",
    "image": "/assets/article-thumbnails/light/absolute-zero-a-self-taught-ai-that-learns-reasoning-from-scratch.webp",
    "category": "Generative AI"
  },
  {
    "title": "MCP vs API: How AI Agents Are Getting a Smarter Standard for Integration",
    "url": "https://www.linkedin.com/pulse/mcp-vs-api-how-ai-agents-getting-smarter-standard-fahim-ahamed-fwgxe",
    "image": "/assets/article-thumbnails/light/mcp-vs-api-how-ai-agents-are-getting-a-smarter-standard-for-integration.webp",
    "category": "AI Engineering"
  },
  {
    "title": "PyTorch vs TensorFlow: Which Deep Learning Framework Should You Use?",
    "url": "https://www.linkedin.com/pulse/pytorch-vs-tensorflow-which-deep-learning-framework-should-ahamed-4ij2e",
    "image": "/assets/article-thumbnails/light/pytorch-vs-tensorflow-which-deep-learning-framework-should-you-use.webp",
    "category": "Deep Learning"
  },
  {
    "title": "Fine-Tuning vs. Prompt Engineering: What's the Best Way to Customize LLMs?",
    "url": "https://www.linkedin.com/pulse/fine-tuning-vs-prompt-engineering-whats-best-way-customize-ahamed-jkxre",
    "image": "/assets/article-thumbnails/light/fine-tuning-vs-prompt-engineering-what-s-the-best-way-to-customize-llms.webp",
    "category": "AI Engineering"
  },
  {
    "title": "Prompt Injection Attacks: A Growing Risk for Generative AI",
    "url": "https://www.linkedin.com/pulse/prompt-injection-attacks-growing-risk-generative-ai-fahim-ahamed-cqpne",
    "image": "/assets/article-thumbnails/light/prompt-injection-attacks-a-growing-risk-for-generative-ai.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Silent Data Failures Are Costly: How Observability Safeguards Your Data Stack",
    "url": "https://www.linkedin.com/pulse/silent-data-failures-costly-how-observability-your-stack-fahim-ahamed-grxre",
    "image": "/assets/article-thumbnails/light/silent-data-failures-are-costly-how-observability-safeguards-your-data-stack.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Data Contracting: Bridging the Gap Between Data Engineering and Data Science",
    "url": "https://www.linkedin.com/pulse/data-contracting-bridging-gap-between-engineering-science-ahamed-lqhle",
    "image": "/assets/article-thumbnails/light/data-contracting-bridging-the-gap-between-data-engineering-and-data-science.webp",
    "category": "Data Science"
  },
  {
    "title": "Knowledge Distillation: How Large Language Models Learn from Each Other",
    "url": "https://www.linkedin.com/pulse/knowledge-distillation-how-large-language-models-learn-fahim-ahamed-2inie",
    "image": "/assets/article-thumbnails/light/knowledge-distillation-how-large-language-models-learn-from-each-other.webp",
    "category": "Generative AI"
  },
  {
    "title": "Privacy-Preserving Machine Learning: Techniques for Safer Data Science",
    "url": "https://www.linkedin.com/pulse/privacy-preserving-machine-learning-techniques-safer-data-ahamed-dar0e",
    "image": "/assets/article-thumbnails/light/privacy-preserving-machine-learning-techniques-for-safer-data-science.webp",
    "category": "Responsible AI"
  },
  {
    "title": "Graph Neural Networks: Unlocking the Power of Graph-Structured Data",
    "url": "https://www.linkedin.com/pulse/graph-neural-networks-unlocking-power-data-fahim-ahamed-uklje",
    "image": "/assets/article-thumbnails/light/graph-neural-networks-unlocking-the-power-of-graph-structured-data.webp",
    "category": "Deep Learning"
  },
  {
    "title": "Dataset Distillation Explained: Building AI Models from Tiny Synthetic Samples",
    "url": "https://www.linkedin.com/pulse/dataset-distillation-explained-building-ai-models-from-fahim-ahamed-yrp2f",
    "image": "/assets/article-thumbnails/light/dataset-distillation-explained-building-ai-models-from-tiny-synthetic-samples.webp",
    "category": "Deep Learning"
  },
  {
    "title": "How Neural Networks Approximate Any Function: Understanding the Universal Approximation Theorem",
    "url": "https://www.linkedin.com/pulse/how-neural-networks-approximate-any-function-universal-fahim-ahamed-gbw0e",
    "image": "/assets/article-thumbnails/light/how-neural-networks-approximate-any-function-understanding-the-universal-approximation-the.webp",
    "category": "Deep Learning"
  },
  {
    "title": "Federated Learning: Revolutionizing Data Privacy in the AI Age",
    "url": "https://www.linkedin.com/pulse/federated-learning-revolutionizing-data-privacy-ai-age-fahim-ahamed-moege",
    "image": "/assets/article-thumbnails/light/federated-learning-revolutionizing-data-privacy-in-the-ai-age.webp",
    "category": "Deep Learning"
  },
  {
    "title": "Multiclass vs. Multilabel Classification: Understanding the Differences Clearly",
    "url": "https://www.linkedin.com/pulse/multiclass-vs-multilabel-classification-understanding-fahim-ahamed-o2zse",
    "image": "/assets/article-thumbnails/light/multiclass-vs-multilabel-classification-understanding-the-differences-clearly.webp",
    "category": "Machine Learning"
  },
  {
    "title": "The Double Descent Phenomenon: Rethinking Overfitting in Machine Learning",
    "url": "https://www.linkedin.com/pulse/double-descent-phenomenon-rethinking-overfitting-machine-fahim-ahamed-skqie",
    "image": "/assets/article-thumbnails/light/the-double-descent-phenomenon-rethinking-overfitting-in-machine-learning.webp",
    "category": "Deep Learning"
  },
  {
    "title": "Demystifying Loss Functions: Choosing the Right One for Your ML Task",
    "url": "https://www.linkedin.com/pulse/demystifying-loss-functions-choosing-right-one-your-ml-fahim-ahamed-ysbxe",
    "image": "/assets/article-thumbnails/light/demystifying-loss-functions-choosing-the-right-one-for-your-ml-task.webp",
    "category": "Deep Learning"
  },
  {
    "title": "The AI Feedback Loop: How Algorithms Change the Data They Learn From",
    "url": "https://www.linkedin.com/pulse/ai-feedback-loop-how-algorithms-change-data-learn-from-fahim-ahamed-iizvf",
    "image": "/assets/article-thumbnails/light/the-ai-feedback-loop-how-algorithms-change-the-data-they-learn-from.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Retraining AI Models: When, Why, and How Often?",
    "url": "https://www.linkedin.com/pulse/retraining-ai-models-when-why-how-often-fahim-ahamed-srjhe",
    "image": "/assets/article-thumbnails/light/retraining-ai-models-when-why-and-how-often.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Synthetic Data in Machine Learning: Innovation or Illusion?",
    "url": "https://www.linkedin.com/pulse/synthetic-data-machine-learning-innovation-illusion-fahim-ahamed-jpybe",
    "image": "/assets/article-thumbnails/light/synthetic-data-in-machine-learning-innovation-or-illusion.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Data Provenance: Why Knowing Where Your Data Comes From Is Crucial",
    "url": "https://www.linkedin.com/pulse/data-provenance-why-knowing-where-your-comes-from-crucial-ahamed-zynxe",
    "image": "/assets/article-thumbnails/light/data-provenance-why-knowing-where-your-data-comes-from-is-crucial.webp",
    "category": "Data Science"
  },
  {
    "title": "Causal Impact Analysis: How to Measure the True Effect of Your Decisions",
    "url": "https://www.linkedin.com/pulse/causal-impact-analysis-how-measure-true-effect-your-decisions-ahamed-vxb3e",
    "image": "/assets/article-thumbnails/light/causal-impact-analysis-how-to-measure-the-true-effect-of-your-decisions.webp",
    "category": "Data Science"
  },
  {
    "title": "Using GenAI Without Oversharing Your Data",
    "url": "https://www.linkedin.com/pulse/using-genai-without-oversharing-your-data-fahim-ahamed-dvtbf",
    "image": "/assets/article-thumbnails/light/using-genai-without-oversharing-your-data.webp",
    "category": "Responsible AI"
  },
  {
    "title": "The Ethics of Data Science: Balancing Innovation and Privacy in a Data-Driven World",
    "url": "https://www.linkedin.com/pulse/ethics-data-science-balancing-innovation-privacy-world-fahim-ahamed-lirnf",
    "image": "/assets/article-thumbnails/light/the-ethics-of-data-science-balancing-innovation-and-privacy-in-a-data-driven-world.webp",
    "category": "Responsible AI"
  },
  {
    "title": "The Evolution of Computer Vision: From Classic Techniques to AI-Powered Systems",
    "url": "https://www.linkedin.com/pulse/evolution-computer-vision-from-classic-techniques-systems-ahamed-tzwfe",
    "image": "/assets/article-thumbnails/light/the-evolution-of-computer-vision-from-classic-techniques-to-ai-powered-systems.webp",
    "category": "Deep Learning"
  },
  {
    "title": "The Future of NLP: Leveraging Large Language Models Responsibly",
    "url": "https://www.linkedin.com/pulse/future-nlp-leveraging-large-language-models-fahim-ahamed-7rede",
    "image": "/assets/article-thumbnails/light/the-future-of-nlp-leveraging-large-language-models-responsibly.webp",
    "category": "Responsible AI"
  },
  {
    "title": "From Data to Decisions: The Role of Data Science in Business Strategy",
    "url": "https://www.linkedin.com/pulse/from-data-decisions-role-science-business-strategy-fahim-ahamed-fxise",
    "image": "/assets/article-thumbnails/light/from-data-to-decisions-the-role-of-data-science-in-business-strategy.webp",
    "category": "Data Science"
  },
  {
    "title": "Why Data Preprocessing is More Important Than the Model Itself",
    "url": "https://www.linkedin.com/pulse/why-data-preprocessing-more-important-than-model-itself-fahim-ahamed-lhyxe",
    "image": "/assets/article-thumbnails/light/why-data-preprocessing-is-more-important-than-the-model-itself.webp",
    "category": "Data Science"
  },
  {
    "title": "The Curse of Dimensionality: Why More Features Aren't Always Better",
    "url": "https://www.linkedin.com/pulse/curse-dimensionality-why-more-features-arent-always-better-ahamed-gpbie",
    "image": "/assets/article-thumbnails/light/the-curse-of-dimensionality-why-more-features-aren-t-always-better.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Data Leakage in Machine Learning: The Silent Model Killer and How to Prevent It",
    "url": "https://www.linkedin.com/pulse/data-leakage-machine-learning-silent-model-killer-how-fahim-ahamed-fnqje",
    "image": "/assets/article-thumbnails/light/data-leakage-in-machine-learning-the-silent-model-killer-and-how-to-prevent-it.webp",
    "category": "Machine Learning"
  },
  {
    "title": "Interpretable Machine Learning: How Much Transparency is Too Much?",
    "url": "https://www.linkedin.com/pulse/interpretable-machine-learning-how-much-transparency-too-fahim-ahamed-zi0nf",
    "image": "/assets/article-thumbnails/light/interpretable-machine-learning-how-much-transparency-is-too-much.webp",
    "category": "Explainable AI"
  },
  {
    "title": "Causal Inference in AI: A New Approach to Model Transparency",
    "url": "https://www.linkedin.com/pulse/causal-inference-ai-new-approach-model-transparency-fahim-ahamed-heorf",
    "image": "/assets/article-thumbnails/light/causal-inference-in-ai-a-new-approach-to-model-transparency.webp",
    "category": "Explainable AI"
  },
  {
    "title": "Counterfactual Explanations: A New Frontier in AI Transparency",
    "url": "https://www.linkedin.com/pulse/counterfactual-explanations-new-frontier-ai-fahim-ahamed-6xhpe/",
    "image": "/assets/article-thumbnails/light/counterfactual-explanations-a-new-frontier-in-ai-transparency.webp",
    "category": "Explainable AI"
  },
  {
    "title": "Shapley Values: The Gold Standard for AI Explainability",
    "url": "https://www.linkedin.com/pulse/shapley-values-gold-standard-ai-explainability-fahim-ahamed-vvfpe/",
    "image": "/assets/article-thumbnails/light/shapley-values-the-gold-standard-for-ai-explainability.webp",
    "category": "Explainable AI"
  },
  {
    "title": "LIME: A Deep Dive into Explainability in AI Models",
    "url": "https://www.linkedin.com/pulse/lime-deep-dive-explainability-ai-models-fahim-ahamed-wl6xe/",
    "image": "/assets/article-thumbnails/light/lime-a-deep-dive-into-explainability-in-ai-models.webp",
    "category": "Explainable AI"
  },
  {
    "title": "Beyond the Black Box: Why Explainability Matters in AI",
    "url": "https://www.linkedin.com/pulse/beyond-black-box-why-explainability-matters-ai-fahim-ahamed-q6gje/",
    "image": "/assets/article-thumbnails/light/beyond-the-black-box-why-explainability-matters-in-ai.webp",
    "category": "Explainable AI"
  },
  {
    "title": "The Hidden Bias in AI - Can We Fix It?",
    "url": "https://www.linkedin.com/pulse/hidden-bias-ai-can-we-fix-fahim-ahamed-1vzae/",
    "image": "/assets/article-thumbnails/light/the-hidden-bias-in-ai-can-we-fix-it.webp",
    "category": "Responsible AI"
  }
];

// Shared by index.html and writing.html. Article fields land inside an innerHTML
// template, so anything with a quote or angle bracket would break out of the markup;
// titles already contain quotes and apostrophes.
function esc(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// Article art comes in light/ and dark/ sets. Pick the one for the active theme at render
// time; site.js swaps them again whenever the theme changes.
function themedSrc(src) {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  return dark ? src.replace('/light/', '/dark/') : src;
}

function articleCard(article) {
  const image = article.image
    ? `<img src="${esc(themedSrc(article.image))}" alt="" loading="lazy" onerror="this.closest('.article-thumb').classList.add('is-empty'); this.remove();" />`
    : '';
  return `<a class="article-card" href="${esc(article.url)}" target="_blank" rel="noopener">`
    + `<span class="article-thumb ${article.image ? '' : 'is-empty'}" data-fallback="${esc(article.category)}">${image}</span>`
    + `<span class="article-body">`
    + `<span class="article-category">${esc(article.category)}</span>`
    + `<span class="article-title">${esc(article.title)}</span>`
    + `</span></a>`;
}
