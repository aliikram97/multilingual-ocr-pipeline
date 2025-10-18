
import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QComboBox,
                             QTextEdit, QFileDialog, QRadioButton, QButtonGroup,
                             QGroupBox, QScrollArea, QProgressBar, QMessageBox)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QFont
from PIL import Image
import pytesseract
from transformers import pipeline, MarianMTModel, MarianTokenizer
import spacy


# Set Tesseract path (adjust based on your installation)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class ProcessingThread(QThread):
    """Background thread for processing to keep UI responsive"""
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, image_path, input_lang, output_lang, text_type):
        super().__init__()
        self.image_path = image_path
        self.input_lang = input_lang
        self.output_lang = output_lang
        self.text_type = text_type
        self.nlp = None

    def run(self):
        try:
            # Step 1: Extract text
            self.progress.emit("Extracting text from image...")
            extracted_text = self.extract_text()

            if not extracted_text.strip():
                self.error.emit("No text detected in the image. Please try another image.")
                return

            # Step 2: Translate text
            self.progress.emit("Translating text...")
            translated_text = self.translate_text(extracted_text)

            # Step 3: Generate summary
            self.progress.emit("Generating summary...")
            summary = self.generate_summary(translated_text)

            # Step 4: Extract named entities
            self.progress.emit("Extracting named entities...")
            entities = self.extract_entities(extracted_text)

            # Emit results
            results = {
                'original_text': extracted_text,
                'translated_text': translated_text,
                'summary': summary,
                'entities': entities
            }
            self.finished.emit(results)

        except Exception as e:
            self.error.emit(f"Error during processing: {str(e)}")

    def extract_text(self):
        """Extract text using Tesseract OCR"""
        img = Image.open(self.image_path)

        # Configure Tesseract based on text type
        if self.text_type == "handwritten":
            # For handwritten text, use specific configuration
            custom_config = r'--oem 3 --psm 6'
        else:
            # For typed text
            custom_config = r'--oem 3 --psm 3'

        # Extract text with language specification
        lang_code = self.get_tesseract_lang_code(self.input_lang)
        text = pytesseract.image_to_string(img, lang=lang_code, config=custom_config)

        return text.strip()

    def get_tesseract_lang_code(self, language):
        """Map language names to Tesseract language codes"""
        lang_map = {
            'English': 'eng',
            'Spanish': 'spa',
            'French': 'fra',
            'German': 'deu',
            'Chinese': 'chi_sim',
            'Arabic': 'ara',
            'Hindi': 'hin',
            'Urdu': 'urd',
            'Japanese': 'jpn',
            'Korean': 'kor'
        }
        return lang_map.get(language, 'eng')

    def translate_text(self, text):
        """Translate text using HuggingFace MarianMT models"""
        if self.input_lang == self.output_lang:
            return text

        try:
            # Get model name for language pair
            model_name = self.get_translation_model(self.input_lang, self.output_lang)

            # Load model and tokenizer
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)

            # Translate in chunks to handle long text
            max_length = 512
            sentences = text.split('.')
            translated_sentences = []

            for sentence in sentences:
                if sentence.strip():
                    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True,
                                       max_length=max_length)
                    outputs = model.generate(**inputs)
                    translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    translated_sentences.append(translated)

            return '. '.join(translated_sentences)

        except Exception as e:
            return f"Translation not available for this language pair. Original text: {text}"

    def get_translation_model(self, src_lang, tgt_lang):
        """Get appropriate MarianMT model name"""
        # Simplified model mapping (expand as needed)
        lang_code_map = {
            'English': 'en',
            'Spanish': 'es',
            'French': 'fr',
            'German': 'de',
            'Chinese': 'zh',
            'Hindi': 'hi',
            'Urdu': 'ur'
        }

        src = lang_code_map.get(src_lang, 'en')
        tgt = lang_code_map.get(tgt_lang, 'en')

        # Most common model for translation to English
        if tgt == 'en':
            return f"Helsinki-NLP/opus-mt-{src}-{tgt}"
        else:
            return f"Helsinki-NLP/opus-mt-{src}-{tgt}"

    def generate_summary(self, text):
        """Generate summary using HuggingFace summarization"""
        try:
            if len(text.split()) < 50:
                return text  # Text too short to summarize

            summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

            # Summarize in chunks if text is too long
            max_chunk = 1024
            if len(text) > max_chunk:
                chunks = [text[i:i + max_chunk] for i in range(0, len(text), max_chunk)]
                summaries = []
                for chunk in chunks:
                    if len(chunk.split()) > 50:
                        summary = summarizer(chunk, max_length=130, min_length=30, do_sample=False)
                        summaries.append(summary[0]['summary_text'])
                return ' '.join(summaries)
            else:
                summary = summarizer(text, max_length=130, min_length=30, do_sample=False)
                return summary[0]['summary_text']

        except Exception as e:
            return f"Summary generation unavailable. Text preview: {text[:200]}..."

    def extract_entities(self, text):
        """Extract named entities (people, places) using spaCy"""
        try:
            if self.nlp is None:
                self.nlp = spacy.load("en_core_web_sm")

            doc = self.nlp(text)

            entities = {
                'people': [],
                'places': [],
                'organizations': [],
                'dates': []
            }

            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    entities['people'].append(ent.text)
                elif ent.label_ in ["GPE", "LOC"]:
                    entities['places'].append(ent.text)
                elif ent.label_ == "ORG":
                    entities['organizations'].append(ent.text)
                elif ent.label_ == "DATE":
                    entities['dates'].append(ent.text)

            # Remove duplicates
            for key in entities:
                entities[key] = list(set(entities[key]))

            return entities

        except Exception as e:
            return {
                'people': [],
                'places': [],
                'organizations': [],
                'dates': [],
                'error': str(e)
            }


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Text Extraction & Translation System")
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QComboBox {
                padding: 5px;
                border: 1px solid #cccccc;
                border-radius: 3px;
            }
            QTextEdit {
                border: 1px solid #cccccc;
                border-radius: 3px;
                padding: 5px;
            }
        """)

        self.image_path = None
        self.processing_thread = None

        self.init_ui()

    def init_ui(self):
        """Initialize the user interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel("Image Text Extraction & Translation System")
        title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #333333; padding: 10px;")
        main_layout.addWidget(title)

        # Input Section
        input_group = QGroupBox("Input Configuration")
        input_layout = QVBoxLayout()

        # Image selection
        img_layout = QHBoxLayout()
        self.img_label = QLabel("No image selected")
        self.img_label.setStyleSheet("padding: 10px; background-color: white; border-radius: 3px;")
        img_layout.addWidget(self.img_label, 1)

        browse_btn = QPushButton("Browse Image")
        browse_btn.clicked.connect(self.browse_image)
        browse_btn.setFixedWidth(150)
        img_layout.addWidget(browse_btn)

        input_layout.addLayout(img_layout)

        # Language selection
        lang_layout = QHBoxLayout()

        lang_layout.addWidget(QLabel("Input Language:"))
        self.input_lang = QComboBox()
        self.input_lang.addItems(['English', 'Spanish', 'French', 'German', 'Chinese',
                                  'Arabic', 'Hindi', 'Urdu', 'Japanese', 'Korean'])
        lang_layout.addWidget(self.input_lang)

        lang_layout.addWidget(QLabel("Output Language:"))
        self.output_lang = QComboBox()
        self.output_lang.addItems(['English', 'Spanish', 'French', 'German', 'Chinese',
                                   'Arabic', 'Hindi', 'Urdu', 'Japanese', 'Korean'])
        lang_layout.addWidget(self.output_lang)

        input_layout.addLayout(lang_layout)

        # Text type selection
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Text Type:"))

        self.text_type_group = QButtonGroup()
        self.typed_radio = QRadioButton("Typed")
        self.handwritten_radio = QRadioButton("Handwritten")
        self.typed_radio.setChecked(True)

        self.text_type_group.addButton(self.typed_radio)
        self.text_type_group.addButton(self.handwritten_radio)

        type_layout.addWidget(self.typed_radio)
        type_layout.addWidget(self.handwritten_radio)
        type_layout.addStretch()

        input_layout.addLayout(type_layout)

        # Process button
        self.process_btn = QPushButton("Process Image")
        self.process_btn.clicked.connect(self.process_image)
        self.process_btn.setFixedHeight(50)
        input_layout.addWidget(self.process_btn)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        input_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #666666; font-style: italic;")
        input_layout.addWidget(self.status_label)

        input_group.setLayout(input_layout)
        main_layout.addWidget(input_group)

        # Results Section
        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout()

        # Scroll area for results
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)

        # Original Text
        scroll_layout.addWidget(QLabel("Original Extracted Text:"))
        self.original_text = QTextEdit()
        self.original_text.setReadOnly(True)
        self.original_text.setMaximumHeight(150)
        scroll_layout.addWidget(self.original_text)

        # Translated Text
        scroll_layout.addWidget(QLabel("Translated Text:"))
        self.translated_text = QTextEdit()
        self.translated_text.setReadOnly(True)
        self.translated_text.setMaximumHeight(150)
        scroll_layout.addWidget(self.translated_text)

        # Summary
        scroll_layout.addWidget(QLabel("Executive Summary:"))
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMaximumHeight(100)
        scroll_layout.addWidget(self.summary_text)

        # Named Entities
        scroll_layout.addWidget(QLabel("Named Entities & Key Points:"))
        self.entities_text = QTextEdit()
        self.entities_text.setReadOnly(True)
        self.entities_text.setMaximumHeight(150)
        scroll_layout.addWidget(self.entities_text)

        scroll.setWidget(scroll_widget)
        results_layout.addWidget(scroll)

        results_group.setLayout(results_layout)
        main_layout.addWidget(results_group)

    def browse_image(self):
        """Open file dialog to select an image"""
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )

        if file_name:
            self.image_path = file_name
            self.img_label.setText(f"Selected: {os.path.basename(file_name)}")

    def process_image(self):
        """Start image processing"""
        if not self.image_path:
            QMessageBox.warning(self, "No Image", "Please select an image first.")
            return

        # Get settings
        input_lang = self.input_lang.currentText()
        output_lang = self.output_lang.currentText()
        text_type = "handwritten" if self.handwritten_radio.isChecked() else "typed"

        # Disable button and show progress
        self.process_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate progress

        # Clear previous results
        self.original_text.clear()
        self.translated_text.clear()
        self.summary_text.clear()
        self.entities_text.clear()

        # Start processing thread
        self.processing_thread = ProcessingThread(
            self.image_path, input_lang, output_lang, text_type
        )
        self.processing_thread.progress.connect(self.update_status)
        self.processing_thread.finished.connect(self.display_results)
        self.processing_thread.error.connect(self.show_error)
        self.processing_thread.start()

    def update_status(self, message):
        """Update status label"""
        self.status_label.setText(message)

    def display_results(self, results):
        """Display processing results"""
        self.original_text.setText(results['original_text'])
        self.translated_text.setText(results['translated_text'])
        self.summary_text.setText(results['summary'])

        # Format entities
        entities = results['entities']
        entities_text = ""

        if entities['people']:
            entities_text += f"👤 People: {', '.join(entities['people'])}\n\n"

        if entities['places']:
            entities_text += f"📍 Places: {', '.join(entities['places'])}\n\n"

        if entities['organizations']:
            entities_text += f"🏢 Organizations: {', '.join(entities['organizations'])}\n\n"

        if entities['dates']:
            entities_text += f"📅 Dates: {', '.join(entities['dates'])}\n\n"

        if not entities_text:
            entities_text = "No named entities detected."

        self.entities_text.setText(entities_text)

        # Reset UI
        self.process_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Processing complete!")

    def show_error(self, error_message):
        """Show error message"""
        QMessageBox.critical(self, "Error", error_message)
        self.process_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText("Error occurred during processing.")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()