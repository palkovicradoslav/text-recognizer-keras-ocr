#!/usr/bin/env python

import random
import editdistance
from PIL import Image
import keras_ocr
from kraken import rpred
from kraken.lib import models
import easyocr
import pytesseract
import subprocess
import sys
import os
import wget

DIRECTORY = '../dataset'


# Evaluate prediction with CER, WER, precision and recall
def eval_predictions(predicted, actual, print_results=True):
    assert len(predicted) == len(actual)

    character_error_rate = 0
    word_error_rate = 0
    precision_avg = 0
    recall_avg = 0

    words = 0
    chars = 0
    chars_predicted = 0

    for pred, label in zip(predicted, actual):
        if len(pred) > 0 and pred[-1] == '\n':
            pred = pred[:-1]

        ed = editdistance.eval(pred, label)

        min_length = min(len(pred), len(label))
        max_length = max(len(pred), len(label))
        correct = min_length - (ed - (max_length - min_length))

        precision_avg += correct
        recall_avg += correct

        character_error_rate += editdistance.eval(pred, label)
        word_error_rate += editdistance.eval(pred.split(), label.split())

        words += len(label.split())
        chars += len(label)
        chars_predicted += len(pred)

    character_error_rate = round(character_error_rate / chars, 4)
    word_error_rate = round(word_error_rate / words, 4)
    precision_avg = round(precision_avg / chars_predicted, 4)
    recall_avg = round(recall_avg / chars, 4)

    if not print_results:
        return character_error_rate, word_error_rate, precision_avg, recall_avg

    print(f"CER: {character_error_rate}, WER: {word_error_rate}, "
          f"precision: {precision_avg}, recall: {recall_avg}\n")
    return None


def test_tesseract():
    print('Testing Tesseract\n')

    # requires installed Tesseract
    if subprocess.run('tesseract --version', shell=True).returncode != 0:
        print("""\n\nPlease check whether you have installed Tesseract
              \nOn Linux try:
              \n\n  $ sudo apt install tesseract-ocr
              \n\nNo Tesseract found\nSkipping Tesseract testing\n\n""")
        return

    pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract'

    predicted = []
    for im in images:
        text = pytesseract.image_to_string(
            Image.open(f'{DIRECTORY}/{im}'), lang='ces', config='--psm 13 --oem 1'
        )
        predicted.append(text)

    eval_predictions(predicted, labels)


# join Keras-OCR predictions into one string
def keras_fix(prediction_groups):
    fixed = []
    for pred in prediction_groups[0]:
        fixed.append((pred[1], pred[0]))
    revised_predictions = keras_ocr.tools.fix_line(fixed)[0]
    text = ""
    for prediction in revised_predictions:
        text += prediction[1] + " "
    return text.strip()


def test_kerasocr():
    print('Testing Keras-OCR\n')

    pipeline = keras_ocr.pipeline.Pipeline()
    det_kwargs = {'text_threshold': 0.25, 'link_threshold': 0.2}

    predicted = []

    # supress the output
    with open(os.devnull, "w") as devnull:
        stdout = sys.stdout
        sys.stdout = devnull

        for im in images:
            predicted.append(
                keras_fix((
                    pipeline.recognize([f'{DIRECTORY}/{im}'],
                                       detection_kwargs=det_kwargs))))
        sys.stdout = stdout

    eval_predictions(predicted, labels)

    # Keras-OCR recognizer only
    print('Testing Keras-OCR recognizer only\n')

    recognizer = keras_ocr.recognition.Recognizer()

    predicted = []

    with open(os.devnull, "w") as devnull:
        stdout = sys.stdout
        sys.stdout = devnull

        for im in images:
            predicted.append((recognizer.recognize(f'{DIRECTORY}/{im}')))

        sys.stdout = stdout

    eval_predictions(predicted, labels)


def test_easyocr():
    print('Testing EasyOCR\n')

    reader = easyocr.Reader(['cs'], gpu=False)

    predicted = []
    for im in images:
        result = reader.readtext(f'{DIRECTORY}/{im}', detail=0)
        result = "".join(result)
        predicted.append(result)

    eval_predictions(predicted, labels)

    # EasyOCR recognizer only
    print('Testing EasyOCR recognizer only\n')

    predicted = []
    for im in images:
        result = reader.recognize(f'{DIRECTORY}/{im}',
                                  detail=0,
                                  horizontal_list=None,
                                  free_list=None)
        result = "".join(result)
        predicted.append(result)

    eval_predictions(predicted, labels)


def download_kraken_model():
    print("Downloading French model for kraken\n")
    url = "https://zenodo.org/record/6657809/files/HTR-United-Manu_McFrench.mlmodel?download=1"
    wget.download(url, "HTR-United-Manu_McFrench.mlmodel")
    print("\nDownload complete\n")


def test_kraken():
    print('Testing kraken\n')

    # French model is from: https://zenodo.org/record/6657809
    # and needs to be downloaded from there
    model_path = "HTR-United-Manu_McFrench.mlmodel"

    if not os.path.exists(model_path):
        download_kraken_model()

    predicted = []

    for im in images:
        cmd_str = f"kraken -i {DIRECTORY}/{im} image.txt\
        binarize segment -x ocr -m HTR-United-Manu_McFrench.mlmodel"
        subprocess.run(
            cmd_str,
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        with open('image.txt', 'r') as file:
            lines = file.readlines()
            pred = ""
            for line in lines:
                pred += line.strip() + " "
            pred.strip()
            predicted.append(pred)

    eval_predictions(predicted, labels)

    # kraken recognizer only
    print('Testing kraken recognizer only\n')

    model = models.load_any(model_path)

    predicted = []
    for im in images:
        im = Image.open(f'{DIRECTORY}/{im}')
        # there are no bounds in the recognizer-only mode,
        # so make one BB that spans the entire image
        bounds = {'script_detection': False,
                  'text_direction': 'horizontal-lr',
                  'boxes': [(0, 0) + im.size]}
        pred_it = rpred.rpred(model, im, bounds)
        for record in pred_it:
            predicted.append(record.prediction)

    eval_predictions(predicted, labels)


# load ground truth
images = []
labels = []
with open(f'{DIRECTORY}/gt.txt', 'r') as file:
    lines = file.readlines()

    random.shuffle(lines)

    for line in lines:
        im, gt = line.strip('\n"').split(', "')

        images.append(im)
        labels.append(gt)

test_tesseract()
test_kerasocr()
test_easyocr()
test_kraken()
