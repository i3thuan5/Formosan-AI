from languages import (
    DEFAULT_GROUP,
    LANGUAGE_CODES_NEW2OLD,
    LANGUAGE_CODES_OLD2NEW,
    LANGUAGE_GROUPS,
    LANGUAGE_NAMES,
    LANGUAGES_BY_GROUP,
)


def test_language_codes_cover_every_translation_code():
    assert set(LANGUAGE_CODES_OLD2NEW.values()) == set(LANGUAGE_CODES_NEW2OLD)
    assert len(LANGUAGE_CODES_OLD2NEW) == 42


def test_south_amis():
    assert LANGUAGE_CODES_OLD2NEW['ami_Sout'] == 'ami-x-iams'


def test_default_group():
    assert DEFAULT_GROUP == '阿美語'


def test_language_groups_follow_translation_language_codes_order():
    codes = []
    for _group, languages in LANGUAGE_GROUPS:
        for _name, code in languages:
            codes.append(code)
    assert codes == list(LANGUAGE_CODES_NEW2OLD)


def test_language_groups_cover_every_code_once():
    codes = []
    for _group, languages in LANGUAGE_GROUPS:
        assert languages
        for _name, code in languages:
            codes.append(code)
    assert len(codes) == len(set(codes)) == 42


def test_language_names_are_unique():
    assert len(set(LANGUAGE_NAMES.values())) == 42


def test_language_names():
    assert LANGUAGE_NAMES['ami-x-pswl'] == '海岸阿美語'
    assert LANGUAGE_NAMES['pyu-x-mkzy'] == '西群卑南語'
    assert LANGUAGE_NAMES['dru-x-ngdr'] == '霧臺魯凱語'
    assert LANGUAGE_NAMES['tsu'] == '鄒語'
    assert LANGUAGE_NAMES['trv-x-truku'] == '太魯閣語'


def test_default_language_is_first_of_group():
    assert LANGUAGES_BY_GROUP['阿美語'][0] == ('南勢阿美語', 'ami-x-iams')
    assert LANGUAGES_BY_GROUP['泰雅語'][0] == ('賽考利克泰雅語', 'tay-x-sql')
    assert LANGUAGES_BY_GROUP['賽德克語'][0] == ('都達賽德克語', 'trv-x-td')
    assert LANGUAGES_BY_GROUP['鄒語'] == [('鄒語', 'tsu')]
