from languages import (
    DEFAULT_GROUP,
    ETHNICITIES,
    FORMOSAN_LANGUAGES_MAP,
    LANGUAGE_CODES,
    LANGUAGE_GROUPS,
    TRANSLATION_LANGUAGE_CODES,
)


def test_language_codes_cover_all_formosan_languages():
    assert set(LANGUAGE_CODES) == set(FORMOSAN_LANGUAGES_MAP.values())
    assert len(LANGUAGE_CODES) == 42


def test_south_amis():
    assert LANGUAGE_CODES['ami_Sout'] == 'ami-x-iams'


def test_ethnicities_are_prefixes_of_formosan_language_names():
    prefixes = set()
    for name in FORMOSAN_LANGUAGES_MAP:
        prefixes.add(name.split('_')[0])
    assert prefixes == set(ETHNICITIES)


def test_language_groups_keys_are_ethnicities():
    groups = []
    for ethnicity in ETHNICITIES:
        groups.append(f'{ethnicity}語')
    assert list(LANGUAGE_GROUPS) == groups


def test_language_groups_follow_translation_language_codes_order():
    # LANGUAGE_GROUPS 與 TRANSLATION_LANGUAGE_CODES 都照「族語及語言別名稱 - 語言別名稱.csv」排序
    codes = []
    for languages in LANGUAGE_GROUPS.values():
        for _label, code in languages:
            codes.append(code)
    assert codes == list(TRANSLATION_LANGUAGE_CODES)


def test_language_groups_cover_every_code_once():
    codes = []
    for languages in LANGUAGE_GROUPS.values():
        assert languages
        for _label, code in languages:
            codes.append(code)
    assert len(codes) == len(set(codes)) == 42


def test_language_groups_labels():
    assert LANGUAGE_GROUPS['阿美語'][0] == ('南勢阿美語', 'ami-x-iams')
    assert LANGUAGE_GROUPS['魯凱語'][1] == ('霧臺魯凱語', 'dru-x-ngdr')
    assert LANGUAGE_GROUPS['鄒語'] == [('鄒語', 'tsu')]


def test_default_group():
    assert DEFAULT_GROUP == '阿美語'


def test_formosan_languages_map_names_and_order():
    # 由 LANGUAGE_GROUPS 產生；名稱要和 tts 的 g2p 語言別名稱一致（mt 呼叫 tts 時直接傳）
    assert list(FORMOSAN_LANGUAGES_MAP) == [
        '南勢阿美語', '秀姑巒阿美語', '海岸阿美語', '馬蘭阿美語', '恆春阿美語',
        '賽考利克泰雅語', '澤敖利泰雅語', '四季泰雅語', '宜蘭澤敖利泰雅語', '汶水泰雅語', '萬大泰雅語',
        '東排灣語', '北排灣語', '中排灣語', '南排灣語',
        '卓群布農語', '卡群布農語', '丹群布農語', '巒群布農語', '郡群布農語',
        '南王卑南語', '知本卑南語', '西群卑南語', '建和卑南語',
        '東魯凱語', '霧臺魯凱語', '大武魯凱語', '多納魯凱語', '茂林魯凱語', '萬山魯凱語',
        '鄒語',
        '賽夏語',
        '雅美語',
        '邵語',
        '噶瑪蘭語',
        '太魯閣語',
        '撒奇萊雅語',
        '都達賽德克語', '德固達雅賽德克語', '德鹿谷賽德克語',
        '拉阿魯哇語',
        '卡那卡那富語',
    ]


def test_formosan_languages_map_codes():
    assert FORMOSAN_LANGUAGES_MAP['南勢阿美語'] == 'ami_Sout'
    assert FORMOSAN_LANGUAGES_MAP['海岸阿美語'] == 'ami_Coas'
    assert FORMOSAN_LANGUAGES_MAP['霧臺魯凱語'] == 'dru_Wuta'
    assert FORMOSAN_LANGUAGES_MAP['德鹿谷賽德克語'] == 'trv_Delu'
    assert FORMOSAN_LANGUAGES_MAP['鄒語'] == 'tsu_Tsou'
    assert FORMOSAN_LANGUAGES_MAP['太魯閣語'] == 'trv_Truk'


def test_formosan_language_names_match_language_groups():
    name_of = {}
    for name, nllb_code in FORMOSAN_LANGUAGES_MAP.items():
        name_of[LANGUAGE_CODES[nllb_code]] = name
    for group, languages in LANGUAGE_GROUPS.items():
        for label, code in languages:
            assert group == f"{name_of[code].split('_')[0]}語", (label, name_of[code])
