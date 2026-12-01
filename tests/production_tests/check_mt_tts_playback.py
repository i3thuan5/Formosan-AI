"""上線後檢查：MT「華語 ⮕ 族語」合成語音，以及 TTS `/synthesize` API。

    $ BASE_URL=https://ai-labs.ilrdf.org.tw python tests/production_tests/check_mt_tts_playback.py
    $ python tests/production_tests/check_mt_tts_playback.py --all-languages  # 第 2 項掃全部語別

全部通過 exit 0，任一項失敗 exit 1。說明見 README.md。
"""
import argparse
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import yaml
from gradio_client.exceptions import AppError

from reporting import check, connect, report_result

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "common"))
from languages import LANGUAGE_GROUPS, TRANSLATION_LANGUAGE_CODES  # noqa: E402

BASE_URL = os.environ.get("BASE_URL", "https://ai-labs.ilrdf.org.tw").rstrip("/")
MT_URL = f"{BASE_URL}/kari-seejiq-tnpusu-ai-hmjil/"
TTS_URL = f"{BASE_URL}/hnang-kari-ai-asi-sluhay/"

# 預設的阿美，加上涵蓋 ṟ、ɨ é、ʉ、大寫 S 與 : 的語別
END_TO_END_LANGUAGES = ["海岸阿美語", "萬大泰雅語", "茂林魯凱語", "卡那卡那富語", "賽夏語"]
SLOW_WARNING_SECONDS = 15
SAMPLE_LANGUAGE_COUNT = 5

REGRESSION_TEXTS = [
    ("海岸阿美語", 'Sowal sa ko singsi, "Ano dafak micodad kita."'),
    ("知本卑南語", 'marengay na sinsi, " temakesi ta nu ʼemanan.」'),
]
UNSUPPORTED_LANGUAGE = "不存在的語別"
SYNTHESIZE_API_NAME = "/synthesize"

# 語言別名稱（如「海岸阿美語」）→ (族語別, 翻譯模型的語言代碼)，順序同 LANGUAGE_GROUPS
LANGUAGES = {}
for _group, _languages in LANGUAGE_GROUPS:
    for _name, _language_code in _languages:
        LANGUAGES[_name] = (_group, TRANSLATION_LANGUAGE_CODES[_language_code])


def load_refs():
    with open(REPO_ROOT / "tts" / "configs" / "refs.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sample_text(refs, language):
    speakers = []
    for speaker in refs:
        if speaker.startswith(language + "_"):
            speakers.append(speaker)
    if len(speakers) == 0:
        raise AssertionError(f"tts/configs/refs.yaml 沒有「{language}」的配音員")
    return refs[speakers[0]]["text"]


def assert_audio(result):
    path = Path(result)
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"沒有拿到音檔：{result!r}")
    path.unlink()


def check_tts_api_contract(tts):
    endpoints = tts.view_api(print_info=False, return_format="dict")["named_endpoints"]
    if SYNTHESIZE_API_NAME not in endpoints:
        raise AssertionError(f"TTS 缺少 {SYNTHESIZE_API_NAME}")
    params = []
    for parameter in endpoints[SYNTHESIZE_API_NAME]["parameters"]:
        params.append(parameter["parameter_name"])
    if params != ["language", "text"]:
        raise AssertionError(f"/synthesize 參數應為 ['language', 'text']，實際為 {params}")


def check_tts_language(tts, refs, language):
    def run():
        text = sample_text(refs, language)
        assert_audio(tts.predict(language, text, api_name=SYNTHESIZE_API_NAME))
        return text
    return run


def check_tts_text(tts, language, text):
    def run():
        assert_audio(tts.predict(language, text, api_name=SYNTHESIZE_API_NAME))
    return run


def check_tts_unsupported_language(tts):
    try:
        result = tts.predict(UNSUPPORTED_LANGUAGE, "abc", api_name=SYNTHESIZE_API_NAME)
    except AppError as e:
        return f"回傳錯誤：{e}"
    raise AssertionError(f"不支援的語別應回傳錯誤，卻回傳了 {result!r}")


def check_end_to_end(mt, refs, language, code):
    def run():
        text = sample_text(refs, language)
        # mt 的語別是 Radio，要先在同一個 session 切換族別，choices 才會包含該語別
        mt.predict(LANGUAGES[language][0], api_name="/to_formosan_languages")
        start = time.time()
        assert_audio(mt.predict(text, code, api_name=SYNTHESIZE_API_NAME))
        elapsed = time.time() - start
        if elapsed > SLOW_WARNING_SECONDS:
            return f"⚠ 合成花了 {elapsed:.1f}s，接近 mt 的 20 秒逾時"
    return run


def parse_args():
    parser = argparse.ArgumentParser(description="上線後檢查 MT 合成語音與 TTS /synthesize API")
    parser.add_argument(
        "--all-languages",
        action="store_true",
        help=f"第 2 項合成全部 {len(LANGUAGES)} 個語別（預設隨機抽 {SAMPLE_LANGUAGE_COUNT} 個）",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"BASE_URL = {BASE_URL}")
    refs = load_refs()
    failures = []

    if args.all_languages:
        languages = list(LANGUAGES)
    else:
        languages = random.SystemRandom().sample(list(LANGUAGES), SAMPLE_LANGUAGE_COUNT)

    with tempfile.TemporaryDirectory(prefix="production-tests-") as download_dir:
        try:
            tts = connect(TTS_URL, download_dir)
        except Exception as e:
            failures.append(("連線 TTS", f"{type(e).__name__}: {e}"))
            print(f"✗ 連不上 TTS：{TTS_URL}（{e}）")
        else:
            run_tts_checks(tts, refs, languages, args.all_languages, failures)

        try:
            mt = connect(MT_URL, download_dir)
        except Exception as e:
            failures.append(("連線 MT", f"{type(e).__name__}: {e}"))
            print(f"✗ 連不上 MT：{MT_URL}（{e}）")
        else:
            run_end_to_end_checks(mt, refs, failures)

    return report_result(failures)


def run_tts_checks(tts, refs, languages, all_languages, failures):
    print("\n[1] TTS API 約定")
    check(f"{SYNTHESIZE_API_NAME}(language, text)", lambda: check_tts_api_contract(tts), failures, service="tts")

    if all_languages:
        print(f"\n[2] TTS 合成全部 {len(languages)} 個語別")
    else:
        print(f"\n[2] TTS 合成隨機抽樣 {len(languages)} 個語別（加 --all-languages 掃全部）")
    for language in languages:
        check(language, check_tts_language(tts, refs, language), failures, service="tts")

    print("\n[3] 已知 bug 回歸")
    for language, text in REGRESSION_TEXTS:
        check(f"{language}：{text}", check_tts_text(tts, language, text), failures, service="tts")
    check(f"不支援的語別「{UNSUPPORTED_LANGUAGE}」", lambda: check_tts_unsupported_language(tts), failures,
          service="tts")


def run_end_to_end_checks(mt, refs, failures):
    print("\n[4] mt → tts 端到端")
    for language in END_TO_END_LANGUAGES:
        check(f"mt → tts {language}", check_end_to_end(mt, refs, language, LANGUAGES[language][1]),
              failures, service="mt")


if __name__ == "__main__":
    sys.exit(main())
