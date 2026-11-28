from src.images import ROOT, read_image
from src.perception import OCR, OCR_REGIONS, parse_fields


def test_local_ocr_reads_a_real_match_hud():
    frame = read_image(ROOT/"references/duringround.png")
    regions = {key: OCR_REGIONS[key] for key in ("hud", "enemies", "currency")}
    fields = parse_fields(OCR().read(frame, regions))
    assert fields == {"chapter": "Planet Greenie", "act": 1, "wave": 3,
                      "currency": 170, "base_health": [90., 90.], "enemies": 4}
