import torch

from data.dataset import GPUCaptionBatches, subset_by_images


def caps(n_img=10, per=5):
    return {"img_idx": torch.arange(n_img).repeat_interleave(per), "tokens": torch.randint(0, 9, (n_img * per, 4))}


def test_grouped_batches_cover_all_and_keep_images_together():
    src = torch.arange(10).float()[:, None]
    b = GPUCaptionBatches(src, caps(), 10, True, "cpu", group_by_image=True)
    seen = 0
    for x, inv, y in b:
        assert len(x) <= 3  # 10 captions span at most 3 images when grouped
        seen += len(y)
    assert seen == 50


def test_ungrouped_returns_per_caption_rows():
    x, inv, y = next(iter(GPUCaptionBatches(torch.randn(10, 2), caps(), 8, True, "cpu")))
    assert inv is None and len(x) == len(y) == 8


def test_subset_by_images_keeps_all_captions():
    c = subset_by_images(caps(), 0.5, 0)
    assert c["img_idx"].unique().numel() == 5 and len(c["tokens"]) == 25
