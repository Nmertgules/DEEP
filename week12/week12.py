"""Fikstür ve konveyör görüntülerinde şablon eşleştirme."""

import argparse
import json
from pathlib import Path

from conveyor_week12 import (
    clean_ranges, scan_video, score_crossings, threshold_plots, threshold_trials, track_crossings, write_counted_video,
)
from data_week12 import FIXTURES, VIDEOS, open_dataset, read_json, write_json
from matching_week12 import compare_numpy, fixture_trials, read_gray, six_methods


def run(source=None, demo=False, output=Path(__file__).with_name("results"), threshold=None):
    if threshold is None:
        threshold = 0.76 if demo else 0.80
    if not 0.50 <= threshold <= 0.99:
        raise ValueError("Video eşiği 0,50 ile 0,99 arasında olmalı.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with open_dataset(source, demo) as data:
        images = {key: read_gray(data / f"fikstur_{key}.png") for key in FIXTURES}
        fixture_truth = {key: read_json(data / f"fikstur_{key}_dogru_cevap.json") for key in FIXTURES}
        fixture_template = read_gray(data / "sablon_parca.png")
        conveyor_template = read_gray(data / "sablon_konveyor.png")

        report = {"veri": "sentetik_demo" if demo else "ders_verisi"}
        report["tek_parca"] = six_methods(images["A"], fixture_template, output)
        report["cepler"] = fixture_trials(images, fixture_template, fixture_truth, output)
        report["numpy_eslestirme"] = compare_numpy(images, fixture_template, fixture_truth, output)

        report["videolar"] = {}
        for name in VIDEOS:
            path = data / f"konveyor_{name}.mp4"
            truth = read_json(data / f"konveyor_{name}_dogru_cevap.json")["gecisler"]
            labels = read_json(data / f"konveyor_{name}_kare_kutulari.json")["kareler"] if name == "zor" else None
            frames, scores = scan_video(path, conveyor_template, labels)
            crossings, labelled = track_crossings(frames, threshold)
            write_counted_video(path, output / f"04_sayim_{name}.mp4", labelled, crossings, conveyor_template.shape)
            report["videolar"][name] = {"esik": threshold, "gecis_kareleri": crossings, **score_crossings(crossings, truth)}
            if name == "zor":
                alt_frames, alt_scores = scan_video(path, fixture_template, labels, minimum=0.39)
                trials = threshold_trials(frames, truth)
                alternate = threshold_trials(alt_frames, truth)
                threshold_plots(trials, scores, alt_scores, output)
                report["esikler"] = {"bant_sablonu": trials, "fikstur_sablonu": alternate,
                                    "bant_hatasiz_araliklar": clean_ranges(trials),
                                    "fikstur_hatasiz_araliklar": clean_ranges(alternate)}
    write_json(output / "sonuclar.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="Ders ZIP arşivi veya açılmış veri klasörü")
    source.add_argument("--demo", action="store_true", help="Yerelde üretilen sentetik örnekle çalış")
    parser.add_argument("--threshold", type=float, help="Video tespit eşiği")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    try:
        result = run(args.data, args.demo, args.out, args.threshold)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"veri": result["veri"], "videolar": result["videolar"],
                      "bant_hatasiz_araliklar": result["esikler"]["bant_hatasiz_araliklar"]}, ensure_ascii=False, indent=2))
