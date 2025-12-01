import unittest
from unittest.mock import Mock, patch, MagicMock, mock_open
import sys
from tools.orchestration_agent import ThinkingCodeGenerator, get_code_with_thinking_agent
from tools.orchestration_agent import main

class TestThinkingCodeGenerator(unittest.TestCase):
    
    def setUp(self):
        self.mock_llm = Mock()
        self.generator = ThinkingCodeGenerator(self.mock_llm)

    @patch('tools.orchestration_agent.get_token')
    @patch('tools.orchestration_agent.RateLimitedAzureChatOpenAI')
    def test_generate_code(self, mock_llm_class, mock_get_token):
        requirements = "Test requirements"
        self.mock_llm.return_value = "Generated code"
        
        result = self.generator._generate_code(requirements)
        
        self.assertEqual(result, "Generated code")
        self.mock_llm.assert_called_once()

    def test_validate_code(self):
        test_code = """
def test_func():
    return True
"""
        result = self.generator._validate_code(test_code)
        self.assertIsInstance(result, dict)
        self.assertIn('syntax', result)
        self.assertIn('requirements', result) 
        self.assertIn('tests', result)

    @patch('tools.orchestration_agent.get_token')
    @patch('tools.orchestration_agent.RateLimitedAzureChatOpenAI')
    def test_generate_with_agent(self, mock_llm_class, mock_get_token):
        self.generator.agent.run = Mock(return_value="Generated code")
        result = self.generator.generate("Test requirements")
        self.assertEqual(result, "Generated code")
        self.generator.agent.run.assert_called_once()

    @patch('tools.orchestration_agent.get_token')
    @patch('tools.orchestration_agent.RateLimitedAzureChatOpenAI')
    @patch('argparse.ArgumentParser.parse_args')
    def test_main_execution(self, mock_args, mock_llm_class, mock_get_token):
        mock_args.return_value = MagicMock(
            input_pdf='files/filenames/ANEURYSM/debug.txt',
            organ_name=None,
            parsed_decision_tree_file='test_tree.txt',
            decision_paths='test_paths.txt',
            parsed_code_output='test_output.py',
            prompts_folder='test_prompts',
            conda_env_path='test_env_path'
        )
        
        test_args = [
            'program_name',
            '-i', 'files/filenames/ANEURYSM/debug.txt',
            '-t', 'test_tree.txt',
            '-d', 'test_paths.txt'
        ]
        
        with patch.object(sys, 'argv', test_args):
            with patch('builtins.open', mock_open()):
                try:
                    main()
                except Exception as e:
                    self.fail(f"Main execution failed with error: {str(e)}")

if __name__ == '__main__':
    unittest.main()