import streamlit as st

from agents.pose_kinematics import MODEL_DIR
from ui.common import config, qwen_model, render_app_download

st.markdown("**Spot it, explain it, fix it, before the injury.** Record a short clip on any phone; MoveSafe tracks "
            "the body, recognises the movement, measures risky patterns rep by rep, explains them simply and "
            "prescribes corrective exercises from a vetted library.")

st.mermaid_chart("""flowchart LR
  A[Phone clip] --> B[Capture quality]
  B --> C[Pose & kinematics<br/>MediaPipe, 33 landmarks]
  C --> D[Movement classifier<br/>squat / landing / run]
  D --> E{MoE-style router}
  E --> F1[Knee alignment]
  E --> F2[Landing mechanics]
  E --> F3[Trunk & hip]
  E --> F4[Squat technique]
  E --> F5[Running gait]
  E --> F6[Symmetry]
  F1 & F2 & F3 & F4 & F5 & F6 --> G[Risk coordinator]
  G --> H[Qwen3 coach explainer]
  G --> I[Qwen3 exercise planner<br/>library only]
  G --> J[(SQLite: angles & flags)]
  J --> K[Qwen3 progress Q&A]
""", alt="MoveSafe pipeline from phone clip through pose, router and six experts to Qwen agents and history")

with st.container(border=True):
    st.markdown("**Safety principle:** pose models measure, rules judge, Qwen explains and coaches. Qwen never "
                "decides whether a movement is risky, sees only numbers (never video), and can recommend only "
                "exercises whose IDs exist in the library; a validator falls back to a rule-based plan otherwise.")
with st.container(border=True):
    st.markdown("**The router.** Each expert is valid only for some movements and camera views (knee valgus needs a "
                "front view; landing softness needs a side view). The router keeps eligible experts, drops those "
                "whose joints are poorly visible, and weights the rest with softmax(log prior + β × visibility), "
                "like the gating network of a Mixture-of-Experts model.")

cfg = config()
model = qwen_model()
pose = sorted(p.name for p in MODEL_DIR.glob("*.task")) if MODEL_DIR.exists() else []
render_app_download("about")

st.subheader("System status", anchor=False)
st.table({"Component": ["Qwen (Ollama)", "Pose models", "Router β / Q_MIN", "Risk bands"],
          "Status": [model or "not available - using templates and rule-based plans",
                     ", ".join(pose) or "downloads on first video",
                     f"{cfg['router']['beta']} / {cfg['router']['q_min']}",
                     f"Low < {cfg['coordinator']['low_max']} ≤ Moderate < {cfg['coordinator']['moderate_max']} ≤ High"]},
         alt="Status of Qwen, pose models and key router settings")
st.caption("MoveSafe is a hackathon prototype for movement screening and coaching. It does not diagnose injuries; "
           "thresholds are starting points that need validation. Anyone with pain or an existing injury should see "
           "a qualified physiotherapist or doctor.")
