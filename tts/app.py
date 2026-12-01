import re
import threading
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

from formosan_tts import FormosanTTS
from languages import DEFAULT_GROUP, LANGUAGE_NAMES, LANGUAGES_BY_GROUP
from utils import render_demo, tsoo_ai_tsu_i

try:
    import spaces

    USING_SPACES = True
except ImportError:
    USING_SPACES = False


def gpu_decorator(func):
    if USING_SPACES:
        return spaces.GPU(func)
    else:
        return func


models_config = OmegaConf.to_object(OmegaConf.load("configs/models.yaml"))
DEFAULT_MODEL_ID = list(models_config.keys())[0]
model_config = models_config[DEFAULT_MODEL_ID]

model_dir = snapshot_download(model_config["repo_id"], revision=model_config["revision"])
device = "cuda" if torch.cuda.is_available() else "cpu"
tts_model = FormosanTTS(model_dir, device=device)

# Gradio 的 concurrency_limit 是每個 event listener 各自算，網頁、自己當配音員、
# mt 呼叫的 synthesize 三個端點最多會同時跑三個合成，所以用全域鎖讓它們排同一個隊。
#
# 換成 Chatterbox 之前，這個鎖是為了 F5-TTS 的 DiT 把 text embedding 快取在 model 上，
# 同時兩個合成會互相用到對方的快取（"Sizes of tensors must match"）。Chatterbox 沒有這個問題：
# 讀 T3.inference 的程式碼，KV cache 是各請求自己的區域變數，只有 self.patched_model
# 會被後來的請求蓋掉，但兩個 backend 包同一個 self.tfmr，應該無害。這是讀程式碼的判斷，沒有實測併發。
#
# 現在保留它，是怕多個合成同時佔用 GPU 顯存：單張 GPU 上併發也不會比較快，只是排隊的方式不同。
# 要拿掉的話，先在測試機拿掉鎖、確認顯存夠，再跑 tests/production_tests/check_tts_concurrency.py。
TTS_LOCK = threading.Lock()

refs_config = OmegaConf.to_object(OmegaConf.load("configs/refs.yaml"))

# 語言別名稱（如 "海岸阿美語"）→ 模型用的語言別代碼（如 "ami-x-pswl"）
LANGUAGE_NAME_TO_CODE = {}
for _language_code, _name in LANGUAGE_NAMES.items():
    LANGUAGE_NAME_TO_CODE[_name] = _language_code


def get_languages_by(ethnicity: str):
    languages = []
    for name, _language_code in LANGUAGES_BY_GROUP[ethnicity]:
        languages.append(name)
    return languages


def get_refs_by_language(language: str):
    return [r for r in refs_config.keys() if r.startswith(language + "_")]


def get_refs_by(ethnicity: str):
    refs = []
    for language in get_languages_by(ethnicity):
        refs.extend(get_refs_by_language(language))
    return refs


@gpu_decorator
def infer(ref_audio, gen_text, language):
    if not ref_audio:
        raise gr.Error("請先錄製或上傳參考音檔。")

    try:
        with TTS_LOCK:
            wav, sample_rate = tts_model.generate(
                gen_text, LANGUAGE_NAME_TO_CODE[language], ref_audio
            )
    except ValueError as e:
        # FormosanTTS 遇到該語別 G2P 表沒有的字元會丟 ValueError
        raise gr.Error(f"文字中有無法轉換的字元：{e}")

    return sample_rate, wav


def normalize_gen_text(gen_text_input: str) -> str:
    # 先移除引號再判斷句尾，避免 `kita."` 補成 `kita.".`，移除引號後變成 `kita..`
    gen_text_input = re.sub(r"[\"“”「」]", "", gen_text_input).strip()
    if len(gen_text_input) == 0:
        raise gr.Error("請勿輸入空字串。")

    if gen_text_input[-1] not in [".", "?", "!", ",", ";", ":"]:
        gen_text_input += "."

    return gen_text_input


with render_demo(
    demo_md_filename="DEMO.md",
    css_paths=[Path(__file__).parent / 'static' / 'css' / 'app.css', ],
    js="""
        function run_tts_block(){
            function addButtonsEvent() {
                const buttons = document.querySelectorAll("#head-html-block button");
                buttons.forEach(button => {
                    button.addEventListener("click", () => {
                        navigator.clipboard.writeText(button.innerText);
                    });
                });
            }

            function remove_gradio5_iframe_issue61() {
                const iframes = document.querySelectorAll('iframe');
                iframes.forEach(iframe => {
                    const parent = iframe.parentNode;
                    if (parent) {
                      parent.removeChild(iframe);
                    }
                });
            }

            function add_overflow_menu_toggler_innertext() {
                const menus = document.querySelectorAll('.overflow-menu');
                menus.forEach(menu => {
                    const button = menu.querySelector('button');
                    if (button) {
                        const info = document.createElement('span');
                        info.innerText = '其餘頁籤選項';
                        info.classList.add('sa-visually-hidden');
                        button.appendChild(info);
                    }
                });
            }
            addButtonsEvent();
            remove_gradio5_iframe_issue61();
            add_overflow_menu_toggler_innertext();
        }
        """,
) as demo:

    gr.HTML(
        "特殊符號請複製使用（滑鼠點擊即可複製）："
        "<button class='sa-btn'>é</button>"
        "<button class='sa-btn'>ṟ</button>"
        "<button class='sa-btn'>ɨ</button>"
        "<button class='sa-btn'>ʉ</button>",
        elem_id="head-html-block",
        elem_classes=["html-no-start-padding"],
        # Gradio 6 的 padding 預設改成 False；html-no-start-padding 是靠負邊距抵銷 padding，要維持 True
        padding=True,
    )

    with gr.Tab("預設配音員"):
        with gr.Row():
            with gr.Column():
                default_speaker_ethnicity = gr.Radio(
                    choices=list(LANGUAGES_BY_GROUP),
                    label="步驟一：選擇族語別",
                    value=DEFAULT_GROUP,
                    elem_classes=["sa-radio-equal"],
                )

                default_speaker_refs = gr.Radio(
                    choices=get_refs_by(
                        default_speaker_ethnicity.value),
                    label="步驟二：選擇配音員",
                    value=get_refs_by(
                        default_speaker_ethnicity.value)[0],
                )

                default_speaker_gen_text_input = gr.Textbox(
                    label="步驟三：輸入文字（上限 300 字元）",
                    value="",
                )

                default_speaker_generate_btn = gr.Button(
                    "步驟四：開始合成", variant="primary"
                )

            with gr.Column():
                default_speaker_audio_output = gr.Audio(
                    label="合成結果", buttons=["download"]
                )
                tsoo_ai_tsu_i()

    with gr.Tab("自己當配音員"):
        with gr.Row():
            with gr.Column():
                custom_speaker_ethnicity = gr.Radio(
                    choices=list(LANGUAGES_BY_GROUP),
                    label="步驟一：選擇族語別與語言別",
                    value=DEFAULT_GROUP,
                    elem_classes=["sa-radio-equal"],
                )

                custom_speaker_language = gr.Radio(
                    choices=get_languages_by(
                        custom_speaker_ethnicity.value),
                    value=get_languages_by(
                        custom_speaker_ethnicity.value)[0],
                    show_label=False,
                )

                custom_speaker_ref_text_input = gr.Textbox(
                    value=refs_config[
                        get_refs_by_language(custom_speaker_language.value)[0]
                    ]["text"],
                    interactive=False,
                    label="步驟二：點選🎙️錄製一段清楚的聲音（建議 3 秒以上，可念下方句子），或上傳音檔",
                    elem_classes="textonly",
                )

                custom_speaker_audio_input = gr.Audio(
                    type="filepath",
                    sources=["microphone", "upload"],
                    waveform_options=gr.WaveformOptions(
                        sample_rate=24000,
                    ),
                    label="錄製或上傳",
                )

                custom_speaker_gen_text_input = gr.Textbox(
                    label="步驟三：輸入合成文字（上限 300 字元）",
                    value="",
                )

                custom_speaker_generate_btn = gr.Button(
                    "步驟四：開始合成", variant="primary"
                )

            with gr.Column():
                custom_speaker_audio_output = gr.Audio(
                    label="合成結果", buttons=["download"]
                )
                tsoo_ai_tsu_i()

    default_speaker_ethnicity.change(
        lambda ethnicity: gr.Radio(
            choices=get_refs_by(ethnicity),
            value=get_refs_by(ethnicity)[0],
        ),
        inputs=[default_speaker_ethnicity],
        outputs=[default_speaker_refs],
    )

    def default_speaker_tts(
        ref: str,
        gen_text_input: str,
    ):
        language = re.sub(r"_[男女]聲[12]?", "", ref)
        ref_audio_input = refs_config[ref]["wav"]

        gen_text_input = normalize_gen_text(gen_text_input)

        return infer(ref_audio_input, gen_text_input, language)

    default_speaker_generate_btn.click(
        default_speaker_tts,
        inputs=[
            default_speaker_refs,
            default_speaker_gen_text_input,
        ],
        outputs=[default_speaker_audio_output],
    )

    def synthesize_by_language(
        language: str,
        text: str,
    ):
        # 給其他服務（如 mt）呼叫，用該語言別第一位配音員合成。
        # 用 Textbox 當輸入，才不會受 Radio choices 限制。
        refs = get_refs_by_language(language)
        if len(refs) == 0:
            raise gr.Error(f"不支援的語言別：{language}")
        return default_speaker_tts(refs[0], text)

    synthesize_language_input = gr.Textbox(visible=False)
    synthesize_text_input = gr.Textbox(visible=False)
    synthesize_audio_output = gr.Audio(visible=False)
    synthesize_btn = gr.Button(visible=False)
    synthesize_btn.click(
        synthesize_by_language,
        inputs=[
            synthesize_language_input,
            synthesize_text_input,
        ],
        outputs=[synthesize_audio_output],
        api_name="synthesize",
    )

    custom_speaker_ethnicity.change(
        lambda ethnicity: gr.Radio(
            choices=get_languages_by(ethnicity),
            value=get_languages_by(ethnicity)[0],
            visible=len(get_languages_by(ethnicity)) > 1,
        ),
        inputs=[custom_speaker_ethnicity],
        outputs=[custom_speaker_language],
    )

    custom_speaker_language.change(
        lambda lang: gr.Textbox(
            value=refs_config[get_refs_by_language(lang)[0]]["text"],
        ),
        inputs=[custom_speaker_language],
        outputs=[custom_speaker_ref_text_input],
    )

    def custom_speaker_tts(
        language: str,
        ref_text_input: str,
        ref_audio_input: str,
        gen_text_input: str,
    ):
        # ref_text_input 只是顯示給使用者念的句子；chatterbox 不需要參考音檔的逐字稿。
        # 參數留著是為了維持 /custom_speaker_tts API 不變。
        gen_text_input = normalize_gen_text(gen_text_input)

        return infer(ref_audio_input, gen_text_input, language)

    custom_speaker_generate_btn.click(
        custom_speaker_tts,
        inputs=[
            custom_speaker_language,
            custom_speaker_ref_text_input,
            custom_speaker_audio_input,
            custom_speaker_gen_text_input,
        ],
        outputs=[custom_speaker_audio_output],
    )

    with gr.Accordion("API 變更說明", open=False):
        gr.Markdown(
            """
202612: 族語別、語言別與配音員的名稱改成和官方「族語及語言別名稱」一致，endpoint 名稱沒有變更。

| 項目 | 原本 | 現在 |
| --- | --- | --- |
| `/synthesize`、`/custom_speaker_tts` 的語言別 | `阿美_海岸`、`卑南_西群`⋯⋯ | `海岸阿美語`、`西群卑南語`⋯⋯ |
| `/default_speaker_tts` 的配音員 | `阿美_海岸_男聲`⋯⋯ | `海岸阿美語_男聲`⋯⋯ |
| 切換族語別（`/lambda`、`/lambda_1`）的族語別 | `阿美`、`泰雅`⋯⋯ | `阿美語`、`泰雅語`⋯⋯ |

配音員改照語言別的官方順序排列，切換族語別後預設的配音員，下列族語別有改變：

| 族語別 | 原本 | 現在 |
| --- | --- | --- |
| 阿美語 | `阿美_海岸_男聲` | `南勢阿美語_女聲` |
| 泰雅語 | `泰雅_四季_女聲` | `賽考利克泰雅語_男聲` |
| 排灣語 | `排灣_中_男聲` | `東排灣語_男聲` |
| 布農語 | `布農_郡群_男聲` | `卓群布農語_女聲` |
| 卑南語 | `卑南_建和_女聲` | `南王卑南語_女聲` |
| 魯凱語 | `魯凱_大武_女聲` | `東魯凱語_女聲` |
| 賽德克語 | `賽德克_德鹿谷_女聲` | `都達賽德克語_女聲` |

`/synthesize` 不受 session 影響，可以直接呼叫，例如：

```python
from gradio_client import Client

client = Client("https://ai-labs.ilrdf.org.tw/hnang-kari-ai-asi-sluhay/")
audio = client.predict("萬大泰雅語", "lokah su", api_name="/synthesize")
```
"""
        )
