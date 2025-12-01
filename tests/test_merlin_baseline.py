import unittest
from unittest.mock import patch, mock_open, MagicMock
import os
from tools.merlin_baseline import main, validate_nii_file, file_or_list, arg_parser

class TestMerlinBaseline(unittest.TestCase):
    def setUp(self):
        self.test_nii_file = "samples/example.nii"
        self.test_prompts = "assets/baseline_paths/pancreas/baseline_paths_pancreas.txt"
        self.test_output = "test_output"
        self.mock_labels = ["label1", "label2"]
        self.mock_itm_results = [
            {"image": self.test_nii_file, "text": "label1", "similarity": 0.8},
            {"image": self.test_nii_file, "text": "label2", "similarity": 0.3}
        ]

    def test_validate_nii_file(self):
        with patch('os.path.isfile') as mock_isfile, \
             patch('nibabel.load') as mock_load:
            
            # Test valid file
            mock_isfile.return_value = True
            mock_load.return_value = MagicMock()
            result = validate_nii_file("valid.nii")
            self.assertIsNotNone(result)

            # Test non-existent file
            mock_isfile.return_value = False
            with self.assertRaises(FileNotFoundError):
                validate_nii_file("nonexistent.nii")

            # Test invalid NIfTI
            mock_isfile.return_value = True
            mock_load.side_effect = Exception("Invalid NIfTI")
            with self.assertRaises(ValueError):
                validate_nii_file("invalid.nii")

    def test_file_or_list(self):
        with patch('os.path.isfile') as mock_isfile, \
             patch('builtins.open', mock_open(read_data="file1.nii\nfile2.nii")):
            
            # Test single file
            mock_isfile.return_value = False
            result = file_or_list("single.nii")
            self.assertEqual(result, ["single.nii"])

            # Test file list
            mock_isfile.return_value = True
            result = file_or_list("list.txt")
            self.assertEqual(result, ["file1.nii", "file2.nii"])

    @patch('sys.argv', ['script.py', '-i', 'test.nii', '-p', 'test_prompts.txt', '-o', 'test_output'])
    @patch('tools.merlin_baseline.validate_nii_file')
    @patch('tools.merlin_baseline.MerlinCTAbdomenVLM')
    @patch('builtins.open', new_callable=mock_open, read_data="label1\nlabel2")
    def test_main_successful_execution(self, mock_file, mock_model_class, mock_validate):
        # Setup model mock
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model
        mock_model.image_text_matching.return_value = self.mock_itm_results

        # Execute main
        main()

        # Verify model operations
        mock_validate.assert_called()
        mock_model.load_model.assert_called_once()
        mock_model.set_heyparams.assert_called_once_with(batch_size=4, num_workers=8)
        mock_model.image_text_matching.assert_called_once()

        # Verify file operations
        mock_file.assert_any_call(self.test_prompts, 'r')
        expected_output = os.path.join(self.test_output, "test.nii.json")
        mock_file.assert_any_call(expected_output, 'w')

    @patch('sys.argv', ['script.py', '-i', 'invalid.nii', '-p', 'test_prompts.txt', '-o', 'test_output'])
    @patch('tools.merlin_baseline.validate_nii_file')
    def test_main_invalid_file(self, mock_validate):
        mock_validate.side_effect = ValueError("Invalid NIfTI file")
        
        # Capture print output
        with patch('builtins.print') as mock_print:
            main()
            mock_print.assert_any_call("Failed to validate file invalid.nii: Invalid NIfTI file")

if __name__ == '__main__':
    unittest.main()