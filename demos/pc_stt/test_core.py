import json
import unittest
from core import BASE,character_error_rate,judge,load_parser,normalize_text


class SpeechInputChecks(unittest.TestCase):
    def test_negation_and_numbers_are_not_erased(self):
        self.assertEqual(normalize_text('아니요, 숨은 안 쉬어요!'),'아니요 숨은 안 쉬어요')
        self.assertEqual(normalize_text('위도 37.567890, 시간 3:20, 값 -3.5.'),'위도 37.567890 시간 3:20 값 -3.5')
        self.assertEqual(normalize_text('119에 신고했어요'),'119에 신고했어요')

    def test_speech_metadata_removed_without_rewriting_words(self):
        self.assertEqual(normalize_text('<|ko|><|NEUTRAL|>숨이 없어요.'),'숨이 없어요')

    def test_cer_counts_missing_negation(self):
        self.assertEqual(character_error_rate('숨을 안 쉬어요','숨을 안쉬어요'),0)
        self.assertGreater(character_error_rate('숨을 안 쉬어요','숨을 쉬어요'),0)
        self.assertIsNone(character_error_rate('','말'))

    def test_format_success_is_not_semantic_success(self):
        config=json.loads((BASE/'config.json').read_text('utf-8'))
        parser=load_parser(str((BASE/config['function_schema']).resolve()))
        expected='<maum_4>(object=1, type=1)<maum_end>'
        wrong='<maum_4>(object=2, type=1)<maum_end>'
        result=judge(wrong,expected,parser)
        self.assertTrue(result['format_valid']);self.assertTrue(result['function_match'])
        self.assertFalse(result['exact_match'])
        self.assertFalse(judge(expected.replace('<maum_end>',''),expected,parser)['format_valid'])
        self.assertIsNone(judge(expected,'',parser)['exact_match'])

    def test_all_reference_cases_follow_the_current_schema(self):
        config=json.loads((BASE/'config.json').read_text('utf-8'))
        parser=load_parser(str((BASE/config['function_schema']).resolve()))
        cases=json.loads((BASE/'test_cases.json').read_text('utf-8'))['cases']
        self.assertEqual(len(cases),6)
        for c in cases:self.assertEqual(parser(c['expected_output'])[0],c['function'])
        self.assertEqual(len({c['function'] for c in cases}),6)


if __name__=='__main__':unittest.main()
