# Settings used by every script in this project.
# Change a value here and it changes everywhere.
# Run all commands from the main project folder (the one that contains "src").

# --- files ---
DATA_FILE = "data/raw/Telco-Customer-Churn.csv"
REPORT_FOLDER = "reports"
MODEL_FOLDER = "models"

DAY1_MODEL_FILE = "models/churn_pipeline.joblib"         # Day 1: logistic regression
DAY1_METRICS_FILE = "models/metrics.json"
CHAMPION_MODEL_FILE = "models/champion_pipeline.joblib"  # Day 2: the best of the three new models
DAY2_COMPARISON_FILE = "models/day2_comparison.json"
DAY3_MODEL_FILE = "models/churn_v3.joblib"               # Day 3: the tuned champion
DAY3_RESULTS_FILE = "models/day3_tuning.json"
DAY4_MODEL_FILE = "models/churn_final.joblib"            # Day 4: the final production model
DAY4_RESULTS_FILE = "models/day4_results.json"
BEST_MODEL_FILE = "models/churn_best_overall.joblib"     # the winner of the full fair comparison
ALL_RESULTS_FILE = "models/all_models_results.json"
ANN_MODEL_FILE = "models/churn_ann.keras"                # Day 5: the Keras neural network
ANN_PREPARE_FILE = "models/churn_ann_prepare.joblib"     # Day 5: the scaling + one-hot step the ANN needs
DAY5_RESULTS_FILE = "models/day5_results.json"
CNN_MODEL_FILE = "models/catalog_cnn.keras"              # Day 6: the catalog image classifier (Fashion-MNIST)
PRODUCT_CNN_MODEL_FILE = "models/catalog_cnn_products.keras"   # Day 6: same idea on real product photos (if the data is present)
DAY6_RESULTS_FILE = "models/day6_results.json"
RESNET_MODEL_FILE = "models/catalog_resnet50.keras"      # Day 7: transfer-learning classifier (large, not committed)
DAY7_RESULTS_FILE = "models/day7_results.json"
DETECTIONS_FILE = "reports/day7_detections.json"         # Day 7: what YOLO found in the sample image
DETECTIONS_IMAGE = "reports/day7_detections.jpg"         # Day 7: the sample image with boxes drawn on it
PRODUCT_IMAGES_FOLDER ="data/fashion_product_images"    # Kaggle: paramaggarwal/fashion-product-images-small (images/ + styles.csv)
SALES_FILE = "data/raw/rossmann/train.csv"               # Kaggle: Rossmann Store Sales (Store, Date, Sales). If missing, made-up sales are used
DEMAND_LSTM_FILE = "models/demand_lstm.keras"            # Day 9: LSTM that forecasts tomorrow's sales
DAY9_RESULTS_FILE = "models/day9_results.json"
SEQ2SEQ_FILE = "models/demand_seq2seq.keras"             # Day 10: Seq2Seq + attention that forecasts the next 4 weeks
DAY10_RESULTS_FILE = "models/day10_results.json"
ATTENTION_IMAGE = "reports/day10_attention.png"          # Day 10: which past days each forecast day looked at
VAE_DECODER_FILE = "models/thin_class_vae_decoder.keras" # Day 11: the part of the VAE that draws new pictures
DAY11_RESULTS_FILE = "models/day11_results.json"
SYNTHETIC_IMAGE = "reports/day11_samples.png"            # Day 11: real pictures next to the VAE's pictures
SENTIMENT_TFIDF_FILE = "models/sentiment_tfidf.joblib"   # Day 12: TF-IDF + logistic regression review-sentiment model
DAY12_RESULTS_FILE = "models/day12_results.json"
SENTIMENT_BERT_FILE = "models/sentiment_bert_head.joblib"  # Day 13: the small classifier that sits on top of DistilBERT
DAY13_RESULTS_FILE = "models/day13_results.json"

# --- column names ---
TARGET_COLUMN = "Churn"          # what we want to predict (Yes / No)
ID_COLUMN = "customerID"         # just a label, not useful for learning
NUMBER_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# --- training settings ---
TEST_SIZE = 0.2          # 20% of customers are kept aside to test the model
RANDOM_STATE = 42        # a fixed number so every run gives the same answer
THRESHOLD = 0.5          # churn probability at or above this means "will churn"

# --- Day 14: LLM assistant (summaries + support chatbot) ---
REVIEW_DATA_PATH = "data/raw/amazon_reviews_sample.csv"       # amazon_polarity schema + product_id
CATALOG_PATH = "data/raw/product_catalog.json"                # products, policies and brand voice
SUMMARIES_PATH = "reports/review_summaries.json"
SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"
SUMMARY_MAX_WORDS = 180
SUMMARY_MAX_LENGTH = 64
SUMMARY_MIN_LENGTH = 12
LLM_MODEL = "gemini-2.0-flash"
LLM_MODEL_ENV = "RETAILMIND_LLM_MODEL"
LLM_API_KEY_ENV = "GOOGLE_API_KEY"

# --- Day 15: diffusion marketing imagery ---
MARKETING_MODEL = "runwayml/stable-diffusion-v1-5"
PROMPT_LIBRARY_PATH = "data/prompt_library.json"
MARKETING_OUTPUT_FOLDER = "reports/marketing"
MARKETING_MANIFEST_PATH = "reports/marketing_assets.json"
MARKETING_STYLES = ("catalog", "lifestyle", "social")
MARKETING_GUIDANCE_SCALE = 7.5
MARKETING_INFERENCE_STEPS = 30
MARKETING_IMAGE_SIZE = 512

# --- Day 16: image variations and promo clips ---
INIT_INDEX_PATH = "data/catalog_init_index.json"
VARIATION_FOLDER = "reports/variations"
VARIATION_MANIFEST_PATH = "reports/variation_manifest.json"
PROMO_FOLDER = "reports/promos"
CAMPAIGN_SET_PATH = "reports/campaign_set.json"
CAMPAIGN_SELECTIONS_PATH = "data/campaign_selections.json"
STRENGTH_SWEEP = (0.35, 0.55, 0.75)
GUIDANCE_SWEEP = (5.0, 7.5, 10.0)
CLIP_STEPS_PER_PAIR = 3
CLIP_FRAME_DURATION_MS = 220

TTS_MODEL = "microsoft/speecht5_tts"
TTS_VOCODER_MODEL = "microsoft/speecht5_hifigan"
TTS_SAMPLE_RATE = 16000
TTS_OUTPUT_FOLDER = "reports/voice"
TTS_MAX_WORDS = 60
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_INDEX_PATH = "reports/clip_index.json"
SEARCH_RESULT_LIMIT = 3

# --- Day 18: RAG knowledge base ---
PRODUCT_STYLES_FILE = "data/fashion_product_images/styles.csv"  # Kaggle: fashion-product-images-small
RAG_INDEX_DIR = "reports/rag_index"
RAG_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RAG_CHUNK_SIZE = 350
RAG_CHUNK_OVERLAP = 60
RAG_TOP_K = 4

# --- Day 20: hybrid retrieval, re-ranking and evaluation ---
RAG_RETRIEVAL_MODE = "hybrid"
RAG_RERANK_ENABLED = True
RAG_CANDIDATE_K = 20
RAG_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RAG_EVAL_DATASET = "data/rag_evaluation.json"
DAY20_EVALUATION_PATH = "reports/day20_evaluation.json"

# --- Day 21: agent tools over Online Retail II ---
ONLINE_RETAIL_FILE = "data/raw/online_retail_sample.csv"
AGENT_MAX_HISTORY = 10

# --- Day 23: PEFT LoRA adapter for grounded RetailMind support ---
DAY23_LORA_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DAY23_LORA_DATA_PATH = "data/retail_support_lora_sft.jsonl"
DAY23_LORA_ADAPTER_DIR = "models/retail_support_lora"
DAY23_LORA_REPORT_PATH = "reports/day23_lora_training.json"
DAY23_LORA_MAX_LENGTH = 512
DAY23_LORA_EPOCHS = 3
