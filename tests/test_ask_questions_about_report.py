
import unittest
import sys
from tools.asking_questions_about_report import main, answer
from unittest.mock import patch, mock_open

class TestReportProcessing(unittest.TestCase):

    @patch('builtins.open', new_callable=mock_open, read_data='{"report": "test report"}')
    @patch('pandas.read_csv')
    @patch('core.utils.azure_openai_utils.get_token', return_value='test_token')
    @patch('core.utils.azure_openai_utils.invoke_with_retry', return_value={"risk_level": "low", "organ": "heart", "explanation": "test explanation"})
    def test_main(self, mock_invoke_with_retry, mock_get_token, mock_read_csv, mock_open):
        test_args = [
            'program_name',
            '--input-report', 'test_report.csv',
            '--prompt', 'test_prompt.txt',
            '--decision-paths', 'test_decision_paths.txt',
            '--output', 'test_output.csv'
        ]
        with patch.object(sys, 'argv', test_args):
            main()
        mock_read_csv.assert_called_once_with('test_report.csv')
        mock_invoke_with_retry.assert_called()

    @patch('core.utils.azure_openai_utils.get_token', return_value='test_token')
    @patch('core.utils.azure_openai_utils.invoke_with_retry', return_value={"risk_level": "low", "organ": "heart", "explanation": "test explanation"})
    def test_answer(self, mock_invoke_with_retry, mock_get_token):
        main_prompt = "test main prompt"
        input_report = "test input report"
        decision_paths = "test decision paths"
        result = answer(main_prompt, input_report, decision_paths)
        self.assertEqual(result, {"risk_level": "low", "organ": "heart", "explanation": "test explanation"})
        mock_invoke_with_retry.assert_called_once()

if __name__ == "__main__":
    unittest.main()