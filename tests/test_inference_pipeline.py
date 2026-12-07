from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import web_demo


@pytest.mark.integration
def test_inference_pipeline():
    ckpt_path = REPO_ROOT / "outputs" / "checkpoints_rlvd" / "best.pt"
    if not ckpt_path.exists():
        pytest.skip(f"Integration checkpoint missing: {ckpt_path}")

    sample_paths = [
        REPO_ROOT / "demo_samples" / "sample_violence_V691.mp4",
        REPO_ROOT / "demo_samples" / "sample_normal_NV344.mp4",
        REPO_ROOT / "demo_samples" / "sample_robbery_087.mp4",
    ]
    missing = [str(p) for p in sample_paths if not p.exists()]
    if missing:
        pytest.skip(f"Demo sample video(s) missing: {missing}")

    web_demo.load_model(ckpt_path)

    for sample_path in sample_paths:
        res = web_demo.process_video_inference(sample_path, threshold=0.35, frames=24)
        assert res["status"] == "success"
        assert (
            res["video_url"] == f"/demo_samples/{sample_path.name}"
            or res["video_url"].startswith(f"/outputs/web_video_cache/{sample_path.stem}_")
        )
        assert res["duration_sec"] > 0
        assert res["native_fps"] > 0
        assert res["fps"] > 0
        assert isinstance(res["is_anomaly"], bool)
        assert res["severity"] in ("NORMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL")

        n_frames = len(res["frames"])
        assert n_frames > 0
        assert len(res["timeline"]) == n_frames
        assert len(res["timeline_scores"]) == n_frames
        assert len(res["sampled_indices"]) == n_frames

        assert isinstance(res["num_entities"], int) and res["num_entities"] >= 0
        assert isinstance(res["num_edges"], int) and res["num_edges"] >= 0
        assert 0.0 <= res["peak_score"] <= 1.0
        assert 0.0 <= res["mean_score"] <= 1.0
        assert all(0.0 <= s <= 1.0 for s in res["timeline_scores"])

        for frame_info, tl_point in zip(res["frames"], res["timeline"]):
            assert 0.0 <= frame_info["score"] <= 1.0
            assert 0.0 <= tl_point["score"] <= 1.0
            assert frame_info["orig_idx"] == tl_point["frame"]
            assert frame_info["num_entities"] >= 0
            assert frame_info["num_edges"] >= 0


if __name__ == "__main__":
    test_inference_pipeline()
