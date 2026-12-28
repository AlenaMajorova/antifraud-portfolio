"""Диагностика одинаковых оценок ResNet без изменения основных прогнозов этапа 12."""
import numpy as np
import pandas as pd
import torch

from tabular_resnet import CFG, OUT, SIGNATURE, TabularResNet, embedding, prepare


@torch.inference_mode()
def export_logits():
    """Восстановить оценки до сигмоиды и сверить их с сохранёнными вероятностями."""
    torch.set_num_threads(1)
    result = {}
    for full in (True, False):
        x, c, dims, ids, _, n = prepare(full)
        for mode in CFG["modes"]:
            if (mode == "full") != full:
                continue
            for seed in CFG["seeds"]:
                tag = OUT / f"{mode}_{seed}"
                state = torch.load(tag.with_suffix(".pt"), map_location="cpu", weights_only=True)
                assert state["protocol"] == SIGNATURE and state["mode"] == mode and state["seed"] == seed
                xx = x[n:]
                if mode in ("graph", "mlp"):
                    sc = state["scaling"]
                    z = embedding("repeated_graph" if mode == "graph" else mode, seed, ids)[n:].copy()
                    z -= sc["mean"].numpy()
                    z /= sc["scale"].numpy()
                    xx = np.column_stack([xx, z])
                model = TabularResNet(xx.shape[1], dims)
                model.load_state_dict(state["model"])
                model.eval()
                batches = zip(torch.from_numpy(xx).split(CFG["batch_size"]),
                              torch.from_numpy(c[n:]).split(CFG["batch_size"]))
                logits = torch.cat([model(num, cat) for num, cat in batches])
                expected = pd.read_parquet(tag.with_suffix(".parquet"))
                np.testing.assert_array_equal(ids[n:], expected.TransactionID)
                np.testing.assert_array_equal(result.setdefault("TransactionID", ids[n:]), ids[n:])
                np.testing.assert_allclose(logits.sigmoid().numpy(), expected.score, rtol=1e-6, atol=1e-6)
                assert torch.isfinite(logits).all()
                result[tag.name] = logits.numpy()
                print("Проверено", tag.name, flush=True)
        del x, c, xx
    tmp = OUT / "logits.partial.parquet"
    pd.DataFrame(result).to_parquet(tmp, index=False)
    tmp.replace(OUT / "logits.parquet")


if __name__ == "__main__":
    export_logits()
