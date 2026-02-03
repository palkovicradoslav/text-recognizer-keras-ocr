Contents of this archive:
	* dataset - the collected dataset of 600 single-line .png images and a text file "gt.txt" with ground-truth transcriptions of the text in the images
	
	* page_transcript - a double-page scan of birth records with transcriptions in four separate text files, each corresponding to one entry on the page
	
	* testing - contains a Python script "testing_tools.py" used to evaluate Tesseract, Keras-OCR, EasyOCR, and kraken on the dataset and a text file "requirements.txt" with libraries necessary to run the script
	
	* training - consists of the following:

		* "trained_fonts.h5" model fine-tuned on the synthetic data
		* "final_model.h5" model fine-tuned on the dataset
		* an IPython notebook "training.ipynb" with the source code used for training
		* directory "synthetic" that includes fonts, backgrounds and source text for artificial data synthesis
		* text file "requirements.txt" with additional libraries that are used in training


If you want to run the "testing_tools.py" script, install the required Python libraries with:

	$ pip install -r testing/requirements.txt

If you want to run the code in "training.ipynb", install the required Python libraries with:

	$ pip install -r testing/requirements.txt
	$ pip install -r training/requirements.txt
