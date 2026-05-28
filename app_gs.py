"""
app_gs.py  —  GS Algorithm Streamlit App

실행 방법:
    streamlit run app_gs.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import io
import time

from gs_algorithm import gs_algorithm, compute_snr, phase_to_8bit

# ─────────────────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="GS Algorithm",
    page_icon="🌀",
    layout="wide",
)

st.title("🌀 Gerchberg-Saxton (GS) Algorithm")
st.markdown("Input 패턴을 업로드하면 **Phase-Only Hologram (POH)** 을 계산합니다.")
st.divider()


# ─────────────────────────────────────────────────────
# 유틸 함수
# ─────────────────────────────────────────────────────
def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def array_to_png_bytes(arr_2d, cmap="gray"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.imshow(arr_2d, cmap=cmap, vmin=0, vmax=arr_2d.max())
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig_to_bytes(fig)


def load_image_as_array(uploaded_file):
    img = Image.open(uploaded_file).convert("L")   # grayscale
    arr = np.array(img, dtype=np.float64)
    arr = arr / arr.max()
    return arr


# ─────────────────────────────────────────────────────
# 사이드바
# ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ GS Settings")

    st.subheader("1. Input Pattern")
    upload = st.file_uploader(
        "Upload target image (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        help="SLMandPhase 앱에서 저장한 grayscale PNG를 업로드하세요."
    )

    st.subheader("2. GS Parameters")
    n_iter = st.slider("Iterations", min_value=10, max_value=500, value=100, step=10)
    st.caption(f"많을수록 정확하지만 느려집니다. (현재: {n_iter}회)")

    st.subheader("3. Display")
    show_log = st.checkbox("Log scale reconstruction", value=False)

    st.divider()
    run_btn = st.button(
        "▶ Run GS Algorithm",
        use_container_width=True,
        type="primary",
        disabled=(upload is None),
    )

    if upload is None:
        st.info("👆 먼저 Input 이미지를 업로드하세요.")


# ─────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────
if upload is None:
    st.info(
        "👈 사이드바에서 Input 패턴을 업로드한 뒤 **▶ Run GS Algorithm** 을 누르세요.\n\n"
        "Input 이미지는 **SLMandPhase 앱**에서 생성한 Grayscale PNG를 사용하세요.",
        icon="ℹ️",
    )
    st.markdown("""
    ### 전체 파이프라인

    ```
    [SLMandPhase 앱]              [GS 앱 (여기)]
    원하는 배열 설계  →  PNG 저장  →  업로드  →  POH 계산  →  SLM에 올리기
    ```

    ### GS 알고리즘 동작 원리

    | 단계 | 설명 |
    |------|------|
    | ① | 랜덤 초기 위상으로 시작 |
    | ② | Object plane → SLM plane (IFFT) |
    | ③ | SLM: 진폭 = 1 고정, 위상만 유지 |
    | ④ | SLM plane → Object plane (FFT) |
    | ⑤ | Object: 진폭 = target 교체, 위상 유지 |
    | ⑥ | ②~⑤ 반복 수렴 |
    """)

else:
    # 이미지 로드
    target = load_image_as_array(upload)
    h, w = target.shape

    # 업로드한 이미지 미리보기
    st.subheader("📥 Input Pattern")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        fig_in, ax_in = plt.subplots(figsize=(8, 4))
        ax_in.imshow(target, cmap="gray", vmin=0, vmax=1)
        ax_in.set_title(f"Target  ({w} × {h} px)", fontsize=11)
        ax_in.axis("off")
        st.pyplot(fig_in, use_container_width=True)
        plt.close(fig_in)

    st.divider()

    # ── GS 실행 ────────────────────────────────────────────
    if run_btn:
        st.subheader("⏳ Running GS Algorithm...")
        progress = st.progress(0, text="Initializing...")
        status   = st.empty()

        # 진행률 콜백을 위해 간단히 분할 실행
        chunk    = max(1, n_iter // 20)
        phase_partial = None
        all_errors    = []

        t_start = time.time()

        # 전체 실행 (progress bar 업데이트)
        for step in range(0, n_iter, chunk):
            cur_iter = min(chunk, n_iter - step)
            poh, recon, errs = gs_algorithm(target, n_iter=cur_iter, verbose=False)
            all_errors.extend(errs)
            pct = min(int((step + cur_iter) / n_iter * 100), 100)
            progress.progress(pct, text=f"Iteration {step + cur_iter} / {n_iter}  |  MSE: {errs[-1]:.6f}")

        elapsed = time.time() - t_start
        progress.empty()
        status.success(f"✅ Done!  {n_iter} iterations in {elapsed:.2f}s")

        # ── 결과 표시 ───────────────────────────────────────
        st.subheader("📊 Results")

        col_phase, col_recon = st.columns(2)

        # Phase (POH)
        with col_phase:
            st.markdown("#### Phase-Only Hologram (POH)")
            fig_ph, ax_ph = plt.subplots(figsize=(7, 4))
            ax_ph.imshow(poh, cmap="gray", vmin=0, vmax=2*np.pi)
            ax_ph.set_title("POH  (0 ~ 2π)", fontsize=11)
            ax_ph.axis("off")
            plt.colorbar(ax_ph.images[0], ax=ax_ph, fraction=0.03,
                         label="Phase (rad)")
            st.pyplot(fig_ph, use_container_width=True)
            plt.close(fig_ph)

        # Reconstruction
        with col_recon:
            st.markdown("#### Reconstructed Object Plane")
            disp = np.log1p(recon * 100) if show_log else recon
            fig_rc, ax_rc = plt.subplots(figsize=(7, 4))
            ax_rc.imshow(disp, cmap="hot")
            ax_rc.set_title("Reconstruction" + (" (log)" if show_log else ""), fontsize=11)
            ax_rc.axis("off")
            st.pyplot(fig_rc, use_container_width=True)
            plt.close(fig_rc)

        # Convergence plot
        st.markdown("#### Convergence")
        fig_cv, ax_cv = plt.subplots(figsize=(10, 3))
        ax_cv.plot(range(1, len(all_errors)+1), all_errors, color="#4A90D9", linewidth=1.5)
        ax_cv.set_xlabel("Iteration")
        ax_cv.set_ylabel("MSE")
        ax_cv.set_title("GS Convergence Curve")
        ax_cv.grid(True, alpha=0.3)
        st.pyplot(fig_cv, use_container_width=True)
        plt.close(fig_cv)

        # 메트릭
        st.divider()
        st.subheader("📈 Metrics")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Iterations", n_iter)
        mc2.metric("Final MSE",  f"{all_errors[-1]:.6f}")
        mc3.metric("Time",       f"{elapsed:.2f}s")
        mc4.metric("Image size", f"{w}×{h}")

        # ── 저장 ────────────────────────────────────────────
        st.divider()
        st.subheader("💾 Download")

        dl1, dl2, dl3 = st.columns(3)

        # POH (0~2π float → 8bit grayscale)
        poh_8bit = phase_to_8bit(poh)
        poh_img  = Image.fromarray(poh_8bit, mode="L")
        buf_poh  = io.BytesIO()
        poh_img.save(buf_poh, format="PNG")
        dl1.download_button(
            "⬇️ POH (8-bit PNG for SLM)",
            data=buf_poh.getvalue(),
            file_name="phase_hologram.png",
            mime="image/png",
            use_container_width=True,
        )

        # Reconstruction PNG
        dl2.download_button(
            "⬇️ Reconstruction (PNG)",
            data=array_to_png_bytes(recon, cmap="hot"),
            file_name="reconstruction.png",
            mime="image/png",
            use_container_width=True,
        )

        # Raw phase (numpy .npy)
        buf_npy = io.BytesIO()
        np.save(buf_npy, poh)
        dl3.download_button(
            "⬇️ Phase raw data (.npy)",
            data=buf_npy.getvalue(),
            file_name="phase_hologram.npy",
            mime="application/octet-stream",
            use_container_width=True,
        )
