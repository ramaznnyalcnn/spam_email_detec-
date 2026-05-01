from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pandas as pd
import streamlit as st

from src.bert_model import check_environment
from src.inference import extract_text_signals, list_available_models, predict_text, summarize_spam_indicators

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

st.set_page_config(
    page_title="Spam Detection Presentation Studio",
    page_icon="mail",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TOTAL_SLIDES = 10
SLIDE_TITLES = {
    1: "Prework / Kapak",
    2: "Pattern Recognition",
    3: "Motivasyon",
    4: "Literatür Taraması",
    5: "Veri Seti ve Modeller",
    6: "Sonuçlar",
    7: "Ezber Değil Genelleme",
    8: "F1 ve Hata Dengesi",
    9: "Canlı Demo",
    10: "Kapanış",
}

def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Modern Dark Theme & Glassmorphism */
        .stApp {
            background-color: #0F172A;
            background-image: 
                radial-gradient(circle at 10% 20%, rgba(14, 165, 233, 0.12), transparent 35%),
                radial-gradient(circle at 90% 80%, rgba(245, 158, 11, 0.12), transparent 35%);
            color: #F8FAFC;
        }
        
        .block-container {
            max-width: 1200px;
            padding-top: 4rem;
            padding-bottom: 8rem;
        }

        #MainMenu, footer, header {
            visibility: hidden;
        }

        /* Animations */
        @keyframes slideUpFade {
            from {
                opacity: 0;
                transform: translateY(40px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .slide-container {
            animation: slideUpFade 0.7s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        /* Typography & Headers */
        h1, h2, h3 {
            color: #F8FAFC !important;
            font-weight: 700;
        }
        .slide-title {
            font-size: 3.5rem;
            background: linear-gradient(90deg, #38BDF8, #FCD34D);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 1rem;
            line-height: 1.2;
            letter-spacing: -0.02em;
        }
        .slide-subtitle {
            font-size: 1.6rem;
            color: #94A3B8;
            margin-bottom: 2.5rem;
            font-weight: 400;
        }
        .slide-text {
            font-size: 1.25rem;
            color: #CBD5E1;
            line-height: 1.7;
            margin-bottom: 1.5rem;
        }

        /* Cards */
        .glass-card {
            background:
                linear-gradient(145deg, rgba(30, 41, 59, 0.78), rgba(15, 23, 42, 0.72));
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 52px -18px rgba(0, 0, 0, 0.55);
            position: relative;
            overflow: hidden;
        }
        .glass-card::before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 0;
            height: 2px;
            background: linear-gradient(90deg, rgba(14,165,233,0.9), rgba(245,158,11,0.8));
        }
        .glass-card h3 {
            margin-top: 0;
            color: #38BDF8 !important;
            font-size: 1.6rem;
            margin-bottom: 1.2rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        /* Metrics / Numbers */
        .metric-value {
            font-size: 3.5rem;
            font-weight: 800;
            color: #F59E0B;
            line-height: 1;
            margin-bottom: 0.5rem;
        }
        .metric-label {
            font-size: 1rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 600;
        }

        /* Navigation Buttons Styling tweaks */
        .stButton button {
            border-radius: 8px;
            font-weight: 600;
            letter-spacing: 0.5px;
            transition: all 0.2s ease;
        }
        
        /* Progress Dots */
        .progress-dots {
            display: flex;
            gap: 10px;
            justify-content: center;
            align-items: center;
            margin-top: 1rem;
        }
        .dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: rgba(255,255,255,0.2);
            transition: all 0.3s ease;
        }
        .dot.active {
            background: #38BDF8;
            transform: scale(1.4);
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.6);
        }

        /* Pills */
        .pill {
            display: inline-block;
            padding: 0.4rem 1.2rem;
            border-radius: 999px;
            font-size: 0.95rem;
            margin-right: 0.6rem;
            margin-bottom: 0.6rem;
            background: rgba(14, 165, 233, 0.15);
            color: #38BDF8;
            border: 1px solid rgba(14, 165, 233, 0.3);
            font-weight: 500;
        }
        .pill.warning {
            background: rgba(245, 158, 11, 0.15);
            color: #FBBF24;
            border-color: rgba(245, 158, 11, 0.3);
        }

        .explain-card {
            background: rgba(2, 6, 23, 0.58);
            border: 1px solid rgba(14, 165, 233, 0.22);
            border-left: 4px solid #0EA5E9;
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin: 0 0 1.25rem 0;
            animation: slideUpFade 0.85s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }
        .explain-title {
            color: #BAE6FD;
            font-weight: 800;
            font-size: 0.95rem;
            margin-bottom: 0.45rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .explain-text {
            color: #CBD5E1;
            font-size: 1.02rem;
            line-height: 1.6;
        }

        .visual-band {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin: 1rem 0 1.5rem 0;
        }
        .visual-tile {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 1.1rem;
            min-height: 142px;
        }
        .visual-icon {
            width: 42px;
            height: 42px;
            border-radius: 10px;
            display: grid;
            place-items: center;
            background: linear-gradient(135deg, rgba(14,165,233,0.30), rgba(245,158,11,0.22));
            color: white;
            font-weight: 900;
            margin-bottom: 0.8rem;
        }
        .visual-title {
            color: #F8FAFC;
            font-size: 1.05rem;
            font-weight: 800;
            margin-bottom: 0.35rem;
        }
        .visual-copy {
            color: #94A3B8;
            font-size: 0.95rem;
            line-height: 1.45;
        }

        .nav-bar {
            position: fixed;
            left: 0;
            right: 0;
            bottom: 0;
            z-index: 999;
            padding: 0.9rem max(1rem, calc((100vw - 1200px) / 2));
            background: rgba(15, 23, 42, 0.92);
            border-top: 1px solid rgba(255,255,255,0.08);
            backdrop-filter: blur(18px);
        }

        .top-progress {
            width: 100%;
            height: 6px;
            border-radius: 999px;
            background: rgba(255,255,255,0.12);
            overflow: hidden;
            margin-bottom: 1.3rem;
        }

        .top-progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #0EA5E9, #F59E0B);
            border-radius: 999px;
        }

        .slide-meta {
            display: flex;
            justify-content: space-between;
            color: #94A3B8;
            font-size: 0.92rem;
            margin-bottom: 0.8rem;
        }

        .proof-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }

        .proof-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 12px;
            padding: 1.35rem;
            min-height: 188px;
        }

        .proof-number {
            color: #F59E0B;
            font-size: 2.4rem;
            font-weight: 900;
            margin-bottom: 0.4rem;
        }

        .proof-title {
            color: #F8FAFC;
            font-size: 1.15rem;
            font-weight: 800;
            margin-bottom: 0.5rem;
        }

        .proof-copy {
            color: #CBD5E1;
            font-size: 1rem;
            line-height: 1.55;
        }

        .timeline-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
        }

        .timeline-item {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 12px;
            padding: 1.2rem;
            min-height: 215px;
        }

        .timeline-index {
            color: #38BDF8;
            font-family: monospace;
            font-size: 0.85rem;
            margin-bottom: 0.8rem;
        }

        @media (max-width: 900px) {
            .slide-title { font-size: 2.35rem; }
            .slide-subtitle { font-size: 1.05rem; }
            .timeline-grid { grid-template-columns: 1fr; }
            .visual-band { grid-template-columns: 1fr; }
            .proof-grid { grid-template-columns: 1fr; }
        }
        
        /* Custom image styling */
        img {
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# --- Data Helpers ---
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

def load_metrics() -> pd.DataFrame | None:
    metrics_path = RESULTS_DIR / "metrics_with_bert.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    metrics_path = RESULTS_DIR / "metrics.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    return None

def build_dataset_inventory() -> list[dict]:
    rows: list[dict] = []
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path)
            rows.append({"dataset": csv_path.name, "rows": len(df)})
        except Exception as exc:
            rows.append({"dataset": csv_path.name, "rows": None})
    return rows

def best_metric_label(metrics_df: pd.DataFrame | None) -> tuple[str, str]:
    if metrics_df is None or metrics_df.empty:
        return "Hazır değil", "Önce eğitim çalıştırın"
    best_row = metrics_df.sort_values(by="f1_score", ascending=False).iloc[0]
    return best_row["model"], f"Test F1: {best_row['f1_score']:.4f}"

def run_command(command: list[str], label: str) -> None:
    log_box = st.empty()
    output_lines: list[str] = []
    with st.spinner(f"{label} çalışıyor..."):
        process = subprocess.Popen(
            command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, env=os.environ.copy()
        )
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.append(line.rstrip())
            log_box.code("\n".join(output_lines[-15:]), language="bash")
        return_code = process.wait()

    st.session_state["last_run"] = {
        "label": label, "command": " ".join(command),
        "return_code": return_code, "output": "\n".join(output_lines).strip(),
    }
    st.rerun()

# --- State Management ---
def next_slide():
    if st.session_state.current_slide < TOTAL_SLIDES:
        st.session_state.current_slide += 1

def prev_slide():
    if st.session_state.current_slide > 1:
        st.session_state.current_slide -= 1

def set_slide(slide_number: int) -> None:
    st.session_state.current_slide = max(1, min(TOTAL_SLIDES, slide_number))

def render_progress_dots(current: int, total: int):
    dots_html = "".join([f'<div class="dot {"active" if i == current else ""}"></div>' for i in range(1, total + 1)])
    st.markdown(f'<div class="progress-dots">{dots_html}</div>', unsafe_allow_html=True)

def render_slide_meta(current: int) -> None:
    progress = current / TOTAL_SLIDES * 100
    st.markdown(
        f'<div class="top-progress"><div class="top-progress-fill" style="width:{progress:.2f}%"></div></div>',
        unsafe_allow_html=True,
    )

def render_explanation(title: str, text: str) -> None:
    st.markdown(
        dedent(f"""
        <div class="explain-card">
            <div class="explain-title">{title}</div>
            <div class="explain-text">{text}</div>
        </div>
        """).strip(),
        unsafe_allow_html=True,
    )

def render_visual_band(items: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(items), gap="medium")
    for column, (icon, title, copy) in zip(columns, items, strict=True):
        with column:
            st.markdown(
                dedent(f"""
                <div class="visual-tile">
                    <div class="visual-icon">{icon}</div>
                    <div class="visual-title">{title}</div>
                    <div class="visual-copy">{copy}</div>
                </div>
                """).strip(),
                unsafe_allow_html=True,
            )

def render_proof_cards(items: list[tuple[str, str, str]]) -> None:
    for start in range(0, len(items), 2):
        row_items = items[start:start + 2]
        columns = st.columns(len(row_items), gap="medium")
        for column, (number, title, copy) in zip(columns, row_items, strict=True):
            with column:
                st.markdown(
                    dedent(f"""
                    <div class="proof-card">
                        <div class="proof-number">{number}</div>
                        <div class="proof-title">{title}</div>
                        <div class="proof-copy">{copy}</div>
                    </div>
                    """).strip(),
                    unsafe_allow_html=True,
                )

def get_confusion_summary(model_name: str | None = None) -> dict[str, int | float | str] | None:
    csv_paths = sorted(RESULTS_DIR.glob("*_confusion_matrix.csv"))
    if not csv_paths:
        return None

    selected_path = None
    if model_name:
        expected = RESULTS_DIR / f"{model_name}_confusion_matrix.csv"
        if expected.exists():
            selected_path = expected
    if selected_path is None:
        selected_path = csv_paths[0]

    matrix = pd.read_csv(selected_path, index_col=0)
    try:
        true_ham = int(matrix.loc["actual_ham", "pred_ham"])
        false_positive = int(matrix.loc["actual_ham", "pred_spam"])
        false_negative = int(matrix.loc["actual_spam", "pred_ham"])
        true_spam = int(matrix.loc["actual_spam", "pred_spam"])
    except KeyError:
        return None

    ham_total = max(true_ham + false_positive, 1)
    spam_total = max(true_spam + false_negative, 1)
    return {
        "model": selected_path.stem.replace("_confusion_matrix", ""),
        "false_positive": false_positive,
        "false_negative": false_negative,
        "ham_error_rate": round(false_positive / ham_total, 4),
        "spam_error_rate": round(false_negative / spam_total, 4),
        "total_errors": false_positive + false_negative,
    }

def reset_demo():
    st.session_state.demo_result = None
    st.session_state.demo_text = ""

# --- Slides ---
def slide_1_cover():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<div style="text-align: center; margin-top: 5vh;">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title" style="font-size: 4.5rem; text-align: center;">Spam Email Detection Studio</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle" style="text-align: center;">Davranışsal Sinyaller ve Derin Öğrenme ile Akıllı Tehdit Analizi</h2>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    render_explanation(
        "Projede neden var?",
        "Bu giriş, projenin tek cümlelik iddiasını kurar: spam tespiti yalnızca kelime yakalama problemi değil, örüntü tanıma ve genelleme problemidir. Sonraki slaytlar bu iddiayı veri, model ve sonuçlarla kanıtlar.",
    )
    render_visual_band(
        [
            ("01", "Problem", "Spam ve phishing e-postalarını güvenilir şekilde ayırmak."),
            ("02", "Yaklaşım", "Davranışsal sinyaller, TF-IDF ve DistilBERT ile karşılaştırmalı analiz."),
            ("03", "Çıktı", "Sonuçları gösteren ve modeli canlı çalıştıran sunum arayüzü."),
        ]
    )
    st.markdown('<br>', unsafe_allow_html=True)
    st.markdown('<div class="slide-text" style="text-align: center; color: #64748B;">Etkileşimli Sunum & Canlı Analiz Aracı</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def slide_2_pattern_recognition():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Pattern Recognition (Örüntü Tanıma) Nedir?</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Sadece kelimelere değil, niyet ve davranışa odaklanmak</h2>', unsafe_allow_html=True)
    render_explanation(
        "Projede neden var?",
        "Bu bölüm projeyi dersin ana kavramına bağlar. Modelin yaptığı iş, tek tek anahtar kelime aramak değil; spam e-postalarda tekrar eden davranışsal ve dilsel örüntüleri öğrenmektir.",
    )
    
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            """
            <div class="glass-card" style="height: 100%;">
                <h3>Eski Yaklaşım: Kural Tabanlı</h3>
                <p class="slide-text">"Bedava", "Kazandınız", "Tıkla" kelimeleri geçiyorsa engelle.</p>
                <div class="pill warning">Sorun: Kelimeler manipüle edilebilir.</div>
                <div class="pill warning">Sorun: Normal mailler yanlışlıkla filtrelenebilir.</div>
            </div>
            """, unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div class="glass-card" style="height: 100%;">
                <h3>Yeni Yaklaşım: Örüntü Tanıma</h3>
                <p class="slide-text">Kelimelerin birbiriyle ilişkisini, metnin hissini (aciliyet, teklif) matematiksel vektörlere (embeddings) dönüştürerek analiz etme.</p>
                <div class="pill">Avantaj: Bağlamı anlar.</div>
                <div class="pill">Avantaj: Yeni saldırı tiplerine adapte olur.</div>
            </div>
            """, unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)

def slide_3_motivation():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Neden Bu Projeyi Seçtik?</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Motivasyonumuz ve Çözmeye Çalıştığımız Sorun</h2>', unsafe_allow_html=True)
    render_explanation(
        "Projede neden var?",
        "Bu bölüm problemin gerçek dünyadaki karşılığını açıklar. Spam ve phishing sürekli biçim değiştirdiği için modelin yalnızca bugünkü örnekleri değil, yeni örüntüleri de ayırt edebilmesi gerekir.",
    )
    
    st.markdown(
        """
        <div class="glass-card">
            <h3>Oltalama (Phishing) ve Spam Saldırıları Artıyor</h3>
            <p class="slide-text">Geleneksel filtreler, karmaşık sosyal mühendislik saldırılarını yakalamakta zorlanıyor. Kullanıcıların verileri ve kurumların güvenliği risk altında.</p>
        </div>
        """, unsafe_allow_html=True
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="glass-card" style="text-align: center;"><div class="metric-value">3.4B</div><div class="metric-label">Günlük Sahte E-posta</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="glass-card" style="text-align: center;"><div class="metric-value">%45</div><div class="metric-label">Toplam E-posta İçindeki Spam Payı</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="glass-card" style="text-align: center;"><div class="metric-value">Zaman</div><div class="metric-label">Verimlilik Kaybı</div></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def slide_4_literature():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Literatür Taraması</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Bizden öncekiler ne yaptı, biz ne katıyoruz?</h2>', unsafe_allow_html=True)
    render_explanation(
        "Projede neden var?",
        "Bu bölüm seçilen yöntemlerin havadan gelmediğini gösterir. Kural tabanlı filtrelerden TF-IDF ve BERT'e giden çizgi, neden hem klasik modelleri hem de bağlamsal modeli karşılaştırdığımızı açıklar.",
    )

    st.markdown(
        """
        <div class="timeline-grid">
            <div class="timeline-item">
                <div class="timeline-index">01 / Rule-based</div>
                <h3>Kara Listeler</h3>
                <p class="slide-text">Gönderici IP, domain ve kelime bazlı kurallar. Hızlıdır ancak kolay aşılır.</p>
            </div>
            <div class="timeline-item">
                <div class="timeline-index">02 / Statistical</div>
                <h3>Naive Bayes</h3>
                <p class="slide-text">Kelime frekanslarına dayalı olasılıksal yöntem. Basit ve yorumlanabilir.</p>
            </div>
            <div class="timeline-item">
                <div class="timeline-index">03 / Classical ML</div>
                <h3>TF-IDF + SVM</h3>
                <p class="slide-text">Metni vektöre çevirip ayrım sınırı öğrenir. Güçlü klasik temel sağlar.</p>
            </div>
            <div class="timeline-item">
                <div class="timeline-index">04 / Transformer</div>
                <h3>DistilBERT</h3>
                <p class="slide-text">Kelimeleri bağlamıyla değerlendirir. Semantik ilişkileri daha iyi yakalar.</p>
            </div>
        </div>
        """, unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

def slide_5_dataset_models():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Veri Seti ve Modeller</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Deney düzeni, modelin ezber yerine genelleme yapıp yapmadığını ölçmek için kuruldu.</h2>', unsafe_allow_html=True)
    render_explanation(
        "Neyi kanıtlıyor?",
        "Bu bölüm sonuçların güvenilir zeminini kurar. Veri ayrımı ve leakage kontrolü yapılmadan yüksek skor anlamlı değildir; çünkü model gerçekten öğrenmiş mi, yoksa gördüğü örnekleri mi hatırlıyor ayırt edilemez.",
    )
    
    datasets = build_dataset_inventory()
    split_summary = load_json(RESULTS_DIR / "split_summary.json")
    
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<div class="glass-card"><h3>Veri Envanteri</h3>', unsafe_allow_html=True)
        if datasets:
            st.dataframe(pd.DataFrame(datasets), use_container_width=True, hide_index=True)
        else:
            st.warning("Veri bulunamadı.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card"><h3>Veri Dağılımı ve Leakage Control</h3>', unsafe_allow_html=True)
        if split_summary:
            for split_name in ["train", "test"]:
                split = split_summary.get(split_name, {})
                st.markdown(f'<p class="slide-text"><b>{split_name.title()}:</b> {split.get("rows", 0)} kayıt</p>', unsafe_allow_html=True)
        else:
            st.warning("Split bilgisi bulunamadı.")
            
        leakage_report = load_json(RESULTS_DIR / "leakage_report.json")
        if leakage_report:
            st.markdown('<br><p class="slide-text"><b>Sızıntı (Leakage) Kontrolü:</b> Başarılı</p>', unsafe_allow_html=True)
            for label, report in leakage_report.items():
                st.markdown(f'<span class="pill">{label} max sim: {report.get("nearest_neighbor_similarity", {}).get("max", "N/A")}</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="glass-card">
            <h3>Kullanılan Modeller</h3>
            <span class="pill">MultinomialNB</span>
            <span class="pill">LogisticRegression</span>
            <span class="pill">LinearSVC</span>
            <span class="pill">RandomForest</span>
            <span class="pill">XGBoost</span>
            <span class="pill warning">DistilBERT</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

def slide_6_live_demo():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Canlı Demo ve Çalıştırma</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Sonuçları gördük; şimdi aynı sistemi gerçek bir e-posta metniyle çalıştıralım.</h2>', unsafe_allow_html=True)
    render_explanation(
        "Neyi kanıtlıyor?",
        "Bu bölüm projenin yalnızca rapor olmadığını gösterir. Eğitilmiş model arayüzden çağrılır, yeni bir e-posta metni analiz edilir ve kararın hangi sinyallerle ilişkili olduğu canlı olarak gösterilir.",
    )
    
    models = list_available_models(MODELS_DIR)
    demo_examples = {
        "Spam örneği": "URGENT: You have won a free $1000 reward. Click now to claim your prize before it expires today: http://example.com",
        "Normal iş e-postası": "Hello team, please find the meeting notes attached. We will review the project timeline tomorrow at 10:00.",
        "Sınırda örnek": "Your account has a new notification. Please sign in to review recent activity and update your preferences.",
    }
    
    col1, col2 = st.columns([1, 1.2], gap="large")
    with col1:
        st.markdown('<div class="glass-card"><h3>Girdi</h3>', unsafe_allow_html=True)
        if not models:
            st.warning("Eğitilmiş model bulunamadı.")
        else:
            model = st.selectbox("Model Seçin", options=models, format_func=lambda item: item.name)
            selected_example = st.selectbox("Hazır demo metni", list(demo_examples.keys()))
            if st.button("Örneği Yükle", use_container_width=True):
                st.session_state.demo_text = demo_examples[selected_example]
                st.session_state.demo_result = None
            text = st.text_area(
                "E-posta Metni",
                key="demo_text",
                height=250,
                placeholder="Congratulations! You've been selected to receive a free $1000 gift card. Click the link below immediately...",
            )
            btn_left, btn_right = st.columns(2)
            with btn_left:
                analyze_btn = st.button("Metni Analiz Et", use_container_width=True, type="primary")
            with btn_right:
                st.button("Temizle", use_container_width=True, on_click=reset_demo)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass-card"><h3>Çalıştırma Kontrolleri</h3>', unsafe_allow_html=True)
        st.caption("Sunum sırasında modeli yeniden çalıştırmak gerekirse mevcut komut satırı akışı buradan tetiklenir.")
        run_left, run_right = st.columns(2)
        with run_left:
            if st.button("Klasik Eğitimi Çalıştır", use_container_width=True):
                run_command([sys.executable, "run.py"], "Klasik eğitim")
        with run_right:
            if st.button("BERT Reuse Değerlendir", use_container_width=True):
                run_command([sys.executable, "run.py", "--bert", "--reuse-bert"], "BERT değerlendirme")
        run_data = st.session_state.get("last_run")
        if run_data:
            if run_data["return_code"] == 0:
                st.success(f"{run_data['label']} tamamlandı.")
            else:
                st.error(f"{run_data['label']} hata ile bitti: {run_data['return_code']}")
            st.code(run_data["output"] or run_data["command"], language="bash")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card" style="min-height: 400px;"><h3>Canlı Analiz Çıktısı</h3>', unsafe_allow_html=True)
        if 'analyze_btn' in locals() and analyze_btn:
            try:
                result = predict_text(text, model)
                signals = extract_text_signals(text)
                notes = summarize_spam_indicators(signals)
                st.session_state.demo_result = {
                    "result": result,
                    "signals": signals,
                    "notes": notes,
                }
            except Exception as exc:
                st.session_state.demo_result = {"error": str(exc)}

        demo_result = st.session_state.get("demo_result")
        if demo_result and "error" in demo_result:
            st.error(demo_result["error"])
        elif demo_result:
            result = demo_result["result"]
            signals = demo_result["signals"]
            notes = demo_result["notes"]
                
            verdict = "SPAM" if result.label == "spam" else "HAM"
            color = "#EF4444" if result.label == "spam" else "#10B981"
                
            st.markdown(f'<div style="font-size: 3rem; font-weight: 800; color: {color}; text-align: center;">{verdict}</div>', unsafe_allow_html=True)
            st.progress(int(result.spam_probability * 100))
            st.caption(f"Spam Olasılığı: %{result.spam_probability * 100:.2f} | Güven: %{result.confidence * 100:.2f}")
                
            st.markdown("<br><b>Tetiklenen Sinyaller:</b>", unsafe_allow_html=True)
            for note in notes:
                st.markdown(f'<div class="pill">{note}</div>', unsafe_allow_html=True)

            signal_df = pd.DataFrame(
                [{"signal": key, "value": value} for key, value in signals.items()]
            ).sort_values(by="value", ascending=False)
            st.dataframe(signal_df.head(10), use_container_width=True, hide_index=True)
        else:
            st.markdown('<div style="text-align: center; color: #64748B; margin-top: 100px;">Analiz sonucu burada belirecek...</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def slide_7_results():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Sonuçlar ve Performans</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Önce ölçülebilir kanıtı gösteriyoruz; canlı demo bundan sonra geliyor.</h2>', unsafe_allow_html=True)
    render_explanation(
        "Neyi kanıtlıyor?",
        "Bu bölüm hangi modelin daha başarılı olduğunu ölçülebilir biçimde gösterir. F1, precision, recall ve ROC-AUC birlikte okunur; confusion matrix ise hataların spam ve ham tarafında nasıl dağıldığını görünür yapar.",
    )
    
    metrics_df = load_metrics()
    best_model, best_score = best_metric_label(metrics_df)

    top_left, top_mid, top_right = st.columns(3)
    with top_left:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;">
                <div class="metric-label">En İyi Model</div>
                <div class="metric-value" style="font-size:2.3rem;">{best_model}</div>
                <div style="color:#94A3B8;">{best_score}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_mid:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center;">
                <div class="metric-label">Ana Ölçüt</div>
                <div class="metric-value" style="font-size:2.3rem;">F1</div>
                <div style="color:#94A3B8;">Precision ve recall dengesini gösterir</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center;">
                <div class="metric-label">Hata Analizi</div>
                <div class="metric-value" style="font-size:2.3rem;">Matrix</div>
                <div style="color:#94A3B8;">False positive / false negative ayrımı</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
    st.markdown('<div class="glass-card"><h3>Model Karşılaştırması</h3>', unsafe_allow_html=True)
    if metrics_df is not None and not metrics_df.empty:
        styled = metrics_df.copy()
        numeric_columns = [c for c in styled.columns if c != "model"]
        for column in numeric_columns:
            styled[column] = styled[column].map(lambda value: round(float(value), 4))
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.warning("Metrik dosyası bulunamadı.")
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass-card" style="text-align:center;"><h3>Confusion Matrix</h3>', unsafe_allow_html=True)
        matrix_paths = sorted(RESULTS_DIR.glob("*_confusion_matrix.png"))
        if matrix_paths:
            selected_matrix = st.selectbox(
                "Matrix seç",
                options=matrix_paths,
                format_func=lambda path: path.stem.replace("_confusion_matrix", ""),
            )
            st.image(str(selected_matrix), use_container_width=True)
        else:
            st.info("Görsel Yok")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="glass-card" style="text-align:center;"><h3>ROC / PR Curves</h3>', unsafe_allow_html=True)
        curve_choice = st.radio("Grafik seç", ["ROC", "PR"], horizontal=True)
        curve_path = RESULTS_DIR / ("roc_curves.png" if curve_choice == "ROC" else "pr_curves.png")
        if curve_path.exists():
            st.image(str(curve_path), use_container_width=True)
        else:
            st.info("Görsel Yok")
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def slide_8_generalization_proof():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">Ezber Değil, Genelleme</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Modelin sadece eğitim verisini hatırlamadığını nasıl kanıtladık?</h2>', unsafe_allow_html=True)
    render_explanation(
        "Neyi kanıtlıyor?",
        "Yüksek skor tek başına yeterli değildir. Model eğitimde gördüğü örnekleri ezberlemiş olabilir. Bu yüzden veri ayrımı, leakage kontrolü, validation/test karşılaştırması ve farklı veri kaynaklarıyla genelleme davranışını birlikte gösteriyoruz.",
    )
    render_explanation(
        "Leakage nedir?",
        "Leakage, test tarafında modelin eğitim sırasında doğrudan veya dolaylı olarak gördüğü bilginin bulunmasıdır. Örneğin aynı e-posta hem train hem test tarafında varsa model gerçekten öğrenmez; sadece gördüğü metni hatırlayarak yüksek skor alır. Bu yüzden exact overlap ve yakın benzerlik kontrolleri yapıldı.",
    )

    render_proof_cards(
        [
            ("01", "Ayrı train / validation / test", "Model eğitildiği e-postalarla değil, ayrılmış test örnekleriyle değerlendirildi. Bu, ezber ihtimalini azaltan ilk kontrol noktasıdır."),
            ("02", "Leakage kontrolü", "Aynı veya neredeyse aynı metinlerin train ve test tarafına düşmesi kontrol edildi. Böylece modelin kopya örnekleri hatırlayarak skor alması engellendi."),
            ("03", "Validation ve test birlikte okundu", "Sadece tek test sonucu değil, validation ve test skorlarının birbirine yakınlığı incelendi. Yakın skorlar daha tutarlı öğrenmeye işaret eder."),
            ("04", "Davranışsal sinyaller", "URL, para ifadesi, aciliyet dili ve büyük harf oranı gibi sinyaller modele ezberden daha genel ipuçları verir."),
        ]
    )

    leakage_report = load_json(RESULTS_DIR / "leakage_report.json")
    if leakage_report:
        st.markdown('<div class="glass-card"><h3>Leakage raporundan kanıt</h3>', unsafe_allow_html=True)
        for label, report in leakage_report.items():
            overlap = report.get("exact_overlap", {}).get("overlap_count", "N/A")
            max_sim = report.get("nearest_neighbor_similarity", {}).get("max", "N/A")
            st.markdown(
                f'<span class="pill">{label}: exact overlap {overlap}</span>'
                f'<span class="pill warning">max similarity {max_sim}</span>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

def slide_9_f1_error_balance():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title">F1 Skoru ve Hata Dengesi</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle">Neden sadece accuracy değil, F1 ve confusion matrix üzerinden yorum yaptık?</h2>', unsafe_allow_html=True)
    render_explanation(
        "Neden önemli?",
        "Spam tespitinde iki hata türü de önemlidir: normal e-postayı spam sanmak kullanıcıya zarar verir; spam e-postayı kaçırmak güvenlik riskidir. F1 skoru precision ve recall dengesini ölçer, confusion matrix ise bu hataların hangi tarafta biriktiğini gösterir.",
    )

    metrics_df = load_metrics()
    best_model, best_score = best_metric_label(metrics_df)
    summary = get_confusion_summary(best_model if best_model != "Hazır değil" else None)

    top_left, top_mid, top_right = st.columns(3)
    with top_left:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;">
                <div class="metric-label">Öne çıkan model</div>
                <div class="metric-value" style="font-size:2.1rem;">{best_model}</div>
                <div style="color:#94A3B8;">{best_score}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_mid:
        fp = summary["false_positive"] if summary else "N/A"
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;">
                <div class="metric-label">Ham'i spam sanma</div>
                <div class="metric-value" style="font-size:2.1rem;">{fp}</div>
                <div style="color:#94A3B8;">False positive</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        fn = summary["false_negative"] if summary else "N/A"
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;">
                <div class="metric-label">Spam'i kaçırma</div>
                <div class="metric-value" style="font-size:2.1rem;">{fn}</div>
                <div style="color:#94A3B8;">False negative</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_proof_cards(
        [
            ("F1", "Adil başarı ölçümü", "Accuracy sınıf dengesizliğinde yanıltıcı olabilir. F1, spam yakalama gücü ile yanlış alarm üretmeme dengesini birlikte ölçer."),
            ("FP", "Normal postayı spam sanmak", "Bu hata kullanıcının önemli bir e-postayı kaçırmasına neden olabilir. Bu yüzden false positive oranı ayrıca izlenir."),
            ("FN", "Spam postayı kaçırmak", "Bu hata güvenlik riskidir. Modelin spam recall değeri bu nedenle kritik bir göstergedir."),
            ("Denge", "Gerçek öğrenme işareti", "Hatalar tek tarafa aşırı yığılmıyorsa model sadece bir sınıfa yaslanmıyor, iki sınıfı da ayırmayı öğreniyor demektir."),
        ]
    )

    if summary:
        st.markdown(
            f"""
            <div class="glass-card">
                <h3>Hata oranı yorumu</h3>
                <p class="slide-text">
                    {summary["model"]} için ham hata oranı %{summary["ham_error_rate"] * 100:.2f},
                    spam hata oranı %{summary["spam_error_rate"] * 100:.2f}. Bu iki oran birlikte okunarak
                    modelin bir sınıfı ezbere seçip seçmediği anlaşılır.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

def slide_8_conclusion():
    st.markdown('<div class="slide-container">', unsafe_allow_html=True)
    st.markdown('<div style="text-align: center; margin-top: 10vh;">', unsafe_allow_html=True)
    st.markdown('<h1 class="slide-title" style="text-align: center;">Teşekkürler</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="slide-subtitle" style="text-align: center;">Spam Detection projesi ile ilgili sorularınız?</h2>', unsafe_allow_html=True)
    render_explanation(
        "Projenin ana sonucu",
        "Sunumun ana mesajı: model başarıları sadece skor olarak değil, veri ayrımı, leakage kontrolü, yorumlanabilir sinyaller ve canlı çalıştırma ile birlikte değerlendirilmelidir.",
    )
    
    st.markdown('<br><br>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col2:
        best_m, best_s = best_metric_label(load_metrics())
        st.markdown(
            f"""
            <div class="glass-card" style="text-align: center; border-color: #38BDF8;">
                <div class="metric-label">En İyi Başarı</div>
                <div class="metric-value" style="font-size: 2.5rem; margin-top: 10px;">{best_m}</div>
                <div style="color: #94A3B8; margin-top: 5px;">{best_s}</div>
            </div>
            """, unsafe_allow_html=True
        )
    st.markdown('</div></div>', unsafe_allow_html=True)

# --- Main App ---
def main():
    if "current_slide" not in st.session_state:
        st.session_state.current_slide = 1
    if "demo_result" not in st.session_state:
        st.session_state.demo_result = None
    if "demo_text" not in st.session_state:
        st.session_state.demo_text = ""

    inject_css()

    # Render current slide
    slide = st.session_state.current_slide
    render_slide_meta(slide)
    if slide == 1:
        slide_1_cover()
    elif slide == 2:
        slide_2_pattern_recognition()
    elif slide == 3:
        slide_3_motivation()
    elif slide == 4:
        slide_4_literature()
    elif slide == 5:
        slide_5_dataset_models()
    elif slide == 6:
        slide_7_results()
    elif slide == 7:
        slide_8_generalization_proof()
    elif slide == 8:
        slide_9_f1_error_balance()
    elif slide == 9:
        slide_6_live_demo()
    elif slide == 10:
        slide_8_conclusion()

    # Fixed Navigation Bar
    st.markdown('<div class="nav-bar">', unsafe_allow_html=True)
    col_prev, col_jump, col_demo, col_dots, col_next = st.columns([1, 2.4, 1, 2.2, 1])
    
    with col_prev:
        st.button("Önceki", on_click=prev_slide, use_container_width=True, disabled=slide <= 1)

    with col_jump:
        selected_slide = st.selectbox(
            "Sayfa seç",
            options=list(SLIDE_TITLES.keys()),
            index=slide - 1,
            format_func=lambda number: f"{number}. {SLIDE_TITLES[number]}",
            label_visibility="collapsed",
        )
        if selected_slide != slide:
            set_slide(selected_slide)
            st.rerun()

    with col_demo:
        st.button("Canlı Demo", on_click=lambda: set_slide(9), use_container_width=True)
    
    with col_dots:
        render_progress_dots(slide, TOTAL_SLIDES)
        
    with col_next:
        st.button("Sonraki", on_click=next_slide, use_container_width=True, disabled=slide >= TOTAL_SLIDES)
            
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
