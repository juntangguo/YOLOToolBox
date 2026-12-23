import unittest
from pathlib import Path

from tests.support import temporary_directory

import cv2
import numpy as np

from core.dataset import (LabelFormatError, read_class_names, read_txt_annotations,
                          read_txt_objects, read_xml_objects)


class DetectionLabelsTests(unittest.TestCase):
    def setUp(self):
        self.context = temporary_directory()
        self.root = Path(self.context.__enter__())
        self.addCleanup(self.context.__exit__, None, None, None)

    def write_label(self, text):
        label = self.root / 'sample.txt'
        label.write_text(text, encoding='utf-8')
        return label

    def test_valid_detection_boxes_and_empty_background(self):
        label = self.write_label('\ufeff# comment\n0 0.5 0.4 0.2 0.4\n')
        objs = read_txt_objects(label, 100, 100, ['cat'])
        self.assertEqual([(o['name'], o['x1'], o['y1'], o['x2'], o['y2']) for o in objs],
                         [('cat', 40, 20, 60, 60)])
        self.assertEqual(read_txt_annotations(self.write_label('')), [])

    def test_other_tasks_and_invalid_coordinates_are_rejected(self):
        invalid = [
            '0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4',  # polygon / OBB
            '0 .5 .5 .2 .2 .1 .1 2',  # pose
            '0 .5 .5 .2',
            '0 .5 .5 0 .2',
            '0 .5 .5 -.2 .2',
            '0 1.5 .5 .2 .2',
            '0 .99 .5 .2 .2',
            '0 .5 .5 nan .2',
            '0 .5 inf .2 .2',
            '-1 .5 .5 .2 .2',
            '1.5 .5 .5 .2 .2',
            '1_0 .5 .5 .2 .2',
            '0 text .5 .2 .2',
        ]
        for row in invalid:
            with self.subTest(row=row):
                label = self.write_label('0 .5 .5 .2 .2\n' + row + '\n')
                with self.assertRaises(LabelFormatError):
                    read_txt_annotations(label)
                with self.assertRaises(LabelFormatError):
                    read_txt_objects(label, 100, 100)

    def test_six_decimal_boundary_rounding_is_accepted(self):
        label = self.write_label('0 0.333333 0.5 0.666667 1\n')
        self.assertEqual(len(read_txt_objects(label, 100, 100)), 1)

    def test_bad_xml_is_rejected_as_a_whole(self):
        xml = self.root / 'bad.xml'
        xml.write_text('<annotation><object><name>cat</name></object></annotation>',
                       encoding='utf-8')
        with self.assertRaises(LabelFormatError):
            read_xml_objects(xml)


class ClassNamesTests(unittest.TestCase):
    def setUp(self):
        self.context = temporary_directory()
        self.root = Path(self.context.__enter__())
        self.addCleanup(self.context.__exit__, None, None, None)

    def test_txt_and_yaml_class_lists(self):
        txt = self.root / 'classes.txt'
        txt.write_text('\ufeffcat\ndog\n', encoding='utf-8')
        self.assertEqual(read_class_names(txt), ['cat', 'dog'])
        yaml_file = self.root / 'data.yaml'
        yaml_file.write_text('names:\n' + ''.join(f'  "{i}": class{i}\n' for i in range(12)),
                             encoding='utf-8')
        self.assertEqual(read_class_names(yaml_file), [f'class{i}' for i in range(12)])
        yaml_file.write_text('names: [旋幽夜蛾, 草地螟]\n', encoding='utf-8')
        self.assertEqual(read_class_names(yaml_file), ['旋幽夜蛾', '草地螟'])

    def test_duplicate_or_empty_class_list_is_rejected(self):
        bad = self.root / 'bad.txt'
        bad.write_text('cat\ncat\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            read_class_names(bad)
        bad.write_text('', encoding='utf-8')
        with self.assertRaises(ValueError):
            read_class_names(bad)


if __name__ == '__main__':
    unittest.main()
