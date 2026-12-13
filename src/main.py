import sys
from pathlib import Path

import joblib
import json
import pandas as pd
import numpy as np
import io
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QAbstractItemView, QProgressBar
)

from csv_validator import GeneExpressionValidator

BASE_DIR = Path(__file__).resolve().parent.parent
BACKGROUND_IMAGE = BASE_DIR / 'assets' / 'images' / 'background.jpg'
METADATA_PATH = BASE_DIR / 'models' / 'model_metadata.json'
MODEL_PATH = BASE_DIR / 'models' / 'random_forest_cancer_model.pkl'
COMPACT_MODEL_PATH = BASE_DIR / 'models' / 'random_forest_compact_500.pkl'
COMPACT_METADATA_PATH = BASE_DIR / 'models' / 'compact_500_metadata.json'
CLASS_NAMES = {
    'BRCA': 'Breast Cancer', 'COAD': 'Colon Cancer',
    'KIRC': 'Kidney Cancer', 'LUAD': 'Lung Cancer',
    'PRAD': 'Prostate Cancer'
}


class BackgroundWidget(QWidget):
    def __init__(self, image_path):
        super().__init__()
        self.background_image = QPixmap(str(image_path))
        self.setObjectName('backgroundPage')

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#0B1120'))
        if not self.background_image.isNull():
            scaled = self.background_image.scaled(
                self.size(), Qt.KeepAspectRatioByExpanding,
                Qt.SmoothTransformation
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
            painter.fillRect(self.rect(), QColor(5, 12, 28, 100))
        painter.end()


class CancerClassificationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('MEGHAWise AI | Multi-Cancer Classification')
        self.resize(1300, 800)
        self.setMinimumSize(950, 650)
        self.validated_data = None
        self.models = {}
        self.active_mode = 'full'
        self.last_prediction = None
        self.last_sample_index = None
        self.shap_explainer = None
        self.uploaded_filename = None
        self.setup_ui()

    def scroll_page(self):
        background = BackgroundWidget(BACKGROUND_IMAGE)
        outer = QVBoxLayout(background)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setObjectName('dashboardScroll')
        content = QWidget()
        content.setObjectName('dashboardContent')
        layout = QVBoxLayout(content)
        layout.setContentsMargins(38, 35, 38, 35)
        layout.setSpacing(20)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        return background, layout

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        sidebar = QWidget()
        sidebar.setObjectName('sidebar')
        sidebar.setFixedWidth(270)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(22, 35, 22, 25)
        sidebar_layout.setSpacing(12)
        logo = QLabel('MEGHAWISE AI')
        logo.setObjectName('logo')
        subtitle = QLabel('Explainable Multi-Cancer\nClassification System')
        subtitle.setObjectName('subtitle')
        sidebar_layout.addWidget(logo)
        sidebar_layout.addWidget(subtitle)
        sidebar_layout.addSpacing(35)

        self.pages = QStackedWidget()
        self.pages.setObjectName('pageStack')
        self.pages.addWidget(self.create_dashboard())
        self.pages.addWidget(self.create_prediction_page())
        self.pages.addWidget(self.create_explainability_page())
        self.pages.addWidget(self.create_model_information_page())

        self.nav_buttons = []
        for text, index in [
            ('Dashboard', 0), ('Cancer Prediction', 1),
            ('Explainable AI', 2), ('Model Information', 3)
        ]:
            button = QPushButton(text)
            button.setObjectName('navButton')
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda checked=False, i=index: self.change_page(i))
            sidebar_layout.addWidget(button)
            self.nav_buttons.append(button)
        sidebar_layout.addStretch()
        footer = QLabel('RESEARCH PROTOTYPE\nEducational Use Only\nNot for Clinical Diagnosis')
        footer.setObjectName('footer')
        footer.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(footer)
        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.pages, 1)
        self.apply_styles()
        self.change_page(0)
        if not BACKGROUND_IMAGE.is_file():
            print('Background image missing:', BACKGROUND_IMAGE)

    def create_stat_card(self, number, label, description):
        card = QFrame()
        card.setObjectName('statCard')
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 18, 20, 18)
        for value, object_name in [
            (number, 'statValue'), (label, 'statLabel'),
            (description, 'statDetail')
        ]:
            text = QLabel(value)
            text.setObjectName(object_name)
            text.setWordWrap(True)
            layout.addWidget(text)
        return card

    def create_cancer_card(self, code, name, count):
        card = QFrame()
        card.setObjectName('cancerCard')
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        for value, object_name in [
            (code, 'cancerCode'), (name, 'cancerName'),
            (f'{count} dataset samples', 'cancerCount')
        ]:
            text = QLabel(value)
            text.setObjectName(object_name)
            text.setWordWrap(True)
            layout.addWidget(text)
        return card

    def create_dashboard(self):
        page, layout = self.scroll_page()
        title = QLabel('Research Dashboard')
        title.setObjectName('pageTitle')
        layout.addWidget(title)
        description = QLabel('Explainable machine learning for multi-cancer classification')
        description.setObjectName('description')
        layout.addWidget(description)
        stats = QGridLayout()
        stats.setSpacing(14)
        for index, args in enumerate([
            ('801', 'Tumour Samples', 'Research dataset'),
            ('20,531', 'Gene Features', 'Original expression measurements'),
            ('5', 'Cancer Classes', 'Supported tumour categories')
        ]):
            stats.addWidget(self.create_stat_card(*args), 0, index)
        layout.addLayout(stats)

        # Live uploaded-dataset information (separate from training data).
        uploaded_heading = QLabel('Currently Uploaded Dataset')
        uploaded_heading.setObjectName('sectionTitle')
        layout.addWidget(uploaded_heading)

        uploaded_grid = QGridLayout()
        uploaded_grid.setSpacing(14)
        self.uploaded_samples_card = self.create_stat_card(
            '—', 'Uploaded Samples', 'No valid CSV uploaded yet'
        )
        self.uploaded_features_card = self.create_stat_card(
            '—', 'Uploaded Gene Features', 'No valid CSV uploaded yet'
        )
        uploaded_grid.addWidget(self.uploaded_samples_card, 0, 0)
        uploaded_grid.addWidget(self.uploaded_features_card, 0, 1)
        layout.addLayout(uploaded_grid)

        self.uploaded_file_status = QLabel(
            'Upload a compatible CSV on the Cancer Prediction page '
            'to see its statistics here.'
        )
        self.uploaded_file_status.setObjectName('description')
        self.uploaded_file_status.setWordWrap(True)
        layout.addWidget(self.uploaded_file_status)

        heading = QLabel('Supported Cancer Types (Trained Model)')
        heading.setObjectName('sectionTitle')
        layout.addWidget(heading)
        grid = QGridLayout()
        grid.setSpacing(12)
        for i, args in enumerate([
            ('BRCA', 'Breast Cancer', 300),
            ('COAD', 'Colon Cancer', 78),
            ('KIRC', 'Kidney Cancer', 146),
            ('LUAD', 'Lung Cancer', 141),
            ('PRAD', 'Prostate Cancer', 136)
        ]):
            grid.addWidget(self.create_cancer_card(*args), i // 3, i % 3)
        layout.addLayout(grid)
        heading = QLabel('How MEGHAWise AI Works')
        heading.setObjectName('sectionTitle')
        layout.addWidget(heading)
        workflow = QLabel(
            '1. Load gene-expression data\n\n'
            '2. Validate features for the selected model (20,531 or 500)\n\n'
            '3. Select a research sample\n\n'
            '4. Run the selected trained Random Forest model\n\n'
            '5. Review model prediction scores'
        )
        workflow.setObjectName('workflowText')
        layout.addWidget(workflow)
        button = QPushButton('Open Cancer Prediction  →')
        button.setObjectName('primaryButton')
        button.setFixedHeight(48)
        button.setMaximumWidth(280)
        button.clicked.connect(lambda: self.change_page(1))
        layout.addWidget(button)
        self.add_disclaimer(layout)
        layout.addStretch()
        return page

    def update_uploaded_dashboard(self, data=None, filename=None):
        # Update only uploaded-dataset cards; the training dataset and
        # the five model-supported classes never change on CSV upload.
        sample_labels = self.uploaded_samples_card.findChildren(QLabel)
        feature_labels = self.uploaded_features_card.findChildren(QLabel)

        if data is None:
            sample_labels[0].setText('—')
            sample_labels[2].setText('No valid CSV uploaded yet')
            feature_labels[0].setText('—')
            feature_labels[2].setText('No valid CSV uploaded yet')
            self.uploaded_file_status.setText(
                'No validated CSV is currently loaded.'
            )
            self.uploaded_filename = None
            return

        sample_labels[0].setText(f'{len(data):,}')
        sample_labels[2].setText('Validated rows in the uploaded CSV')
        feature_labels[0].setText(f'{data.shape[1]:,}')
        feature_labels[2].setText('Validated gene-expression columns')
        self.uploaded_filename = filename
        self.uploaded_file_status.setText(
            f'Active model: {self.model_selector.currentText()} | '
            f'Loaded file: {filename} | '
            f'{len(data):,} sample(s) ready for research classification. '
            'The five supported cancer classes belong to the trained model '
            'and do not change when a different CSV is uploaded.'
        )

    def add_disclaimer(self, layout):
        disclaimer = QLabel(
            'Research and educational prototype only. This model distinguishes '
            'five tumour types in a research dataset. It cannot detect cancer '
            'versus healthy tissue and must not be used for clinical diagnosis.'
        )
        disclaimer.setObjectName('disclaimer')
        disclaimer.setWordWrap(True)
        layout.addWidget(disclaimer)

    def create_prediction_page(self):
        page, layout = self.scroll_page()
        title = QLabel('Cancer Prediction')
        title.setObjectName('pageTitle')
        layout.addWidget(title)
        description = QLabel(
            'Choose the full or compact Random Forest model, upload matching '
            'research gene-expression data, then classify a sample.'
        )
        description.setObjectName('description')
        description.setWordWrap(True)
        layout.addWidget(description)

        panel = QFrame()
        panel.setObjectName('infoPanel')
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(25, 25, 25, 25)
        panel_layout.setSpacing(12)
        heading = QLabel('Select Classification Model')
        heading.setObjectName('sectionTitle')
        panel_layout.addWidget(heading)
        self.model_selector = QComboBox()
        self.model_selector.addItem('Full Model — 20,531 genes', 'full')
        self.model_selector.addItem('Compact Model — 500 selected genes', 'compact')
        self.model_selector.currentIndexChanged.connect(self.change_model_mode)
        panel_layout.addWidget(self.model_selector)
        self.model_requirements = QLabel(
            'Full model: upload all 20,531 expected gene columns.'
        )
        self.model_requirements.setWordWrap(True)
        panel_layout.addWidget(self.model_requirements)
        heading = QLabel('Upload Gene-Expression Dataset')
        heading.setObjectName('sectionTitle')
        panel_layout.addWidget(heading)
        self.file_label = QLabel('No CSV file selected')
        self.file_label.setWordWrap(True)
        panel_layout.addWidget(self.file_label)
        browse = QPushButton('Browse CSV File')
        browse.setObjectName('primaryButton')
        browse.setFixedHeight(45)
        browse.setMaximumWidth(220)
        browse.clicked.connect(self.browse_csv)
        panel_layout.addWidget(browse)
        self.validation_status = QLabel('Waiting for a CSV file...')
        self.validation_status.setWordWrap(True)
        panel_layout.addWidget(self.validation_status)
        layout.addWidget(panel)

        heading = QLabel('Data Preview (first 5 rows, first 8 genes)')
        heading.setObjectName('sectionTitle')
        layout.addWidget(heading)
        self.preview_table = QTableWidget()
        self.preview_table.setMinimumHeight(225)
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.preview_table)

        prediction_panel = QFrame()
        prediction_panel.setObjectName('infoPanel')
        prediction_layout = QVBoxLayout(prediction_panel)
        prediction_layout.setContentsMargins(25, 25, 25, 25)
        prediction_layout.setSpacing(14)
        heading = QLabel('Predict Selected Research Sample')
        heading.setObjectName('sectionTitle')
        prediction_layout.addWidget(heading)
        self.sample_selector = QComboBox()
        self.sample_selector.setEnabled(False)
        self.sample_selector.addItem('Upload a valid CSV first')
        self.sample_selector.currentIndexChanged.connect(self.clear_prediction)
        prediction_layout.addWidget(self.sample_selector)
        self.predict_button = QPushButton('Predict Cancer Type')
        self.predict_button.setObjectName('primaryButton')
        self.predict_button.setFixedHeight(45)
        self.predict_button.setEnabled(False)
        self.predict_button.clicked.connect(self.predict_sample)
        prediction_layout.addWidget(self.predict_button)
        self.prediction_result = QLabel('No prediction yet.')
        self.prediction_result.setObjectName('resultLabel')
        self.prediction_result.setWordWrap(True)
        prediction_layout.addWidget(self.prediction_result)
        self.score_bars = {}
        for code in CLASS_NAMES:
            row = QHBoxLayout()
            label = QLabel(code)
            label.setFixedWidth(55)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setFormat('0.0%')
            row.addWidget(label)
            row.addWidget(bar)
            prediction_layout.addLayout(row)
            self.score_bars[code] = bar
        layout.addWidget(prediction_panel)
        self.add_disclaimer(layout)
        layout.addStretch()
        return page

    def browse_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Select Gene-Expression CSV File',
            str(BASE_DIR / 'dataset'), 'CSV Files (*.csv)'
        )
        if not path:
            return
        self.clear_uploaded_data()
        self.sample_selector.blockSignals(True)
        self.sample_selector.clear()
        self.sample_selector.setEnabled(False)
        self.sample_selector.blockSignals(False)
        self.predict_button.setEnabled(False)
        self.clear_prediction()
        self.preview_table.clear()
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnCount(0)
        self.file_label.setText(f'Selected file: {Path(path).name}')
        self.validation_status.setText('Validating CSV data...')
        QApplication.processEvents()
        try:
            if self.active_mode == 'full':
                validator = GeneExpressionValidator(METADATA_PATH)
                data = validator.validate(path)
            else:
                data = self.validate_compact_csv(path)
            self.validated_data = data
            self.update_uploaded_dashboard(data, Path(path).name)
            self.validation_status.setText(
                f'VALIDATION SUCCESSFUL\nSamples: {len(data)}\n'
                f'Gene features: {data.shape[1]}\n'
                f'Model: {self.model_selector.currentText()}\n'
                'Ready for classification.'
            )
            preview = data.iloc[:5, :8]
            self.preview_table.setRowCount(len(preview))
            self.preview_table.setColumnCount(len(preview.columns))
            self.preview_table.setHorizontalHeaderLabels(preview.columns.tolist())
            for r in range(len(preview)):
                for c in range(len(preview.columns)):
                    self.preview_table.setItem(
                        r, c, QTableWidgetItem(f'{preview.iat[r, c]:.4f}')
                    )
            self.preview_table.resizeColumnsToContents()
            self.sample_selector.blockSignals(True)
            self.sample_selector.addItems(
                [f'Sample {i + 1}' for i in range(len(data))]
            )
            self.sample_selector.setEnabled(True)
            self.sample_selector.blockSignals(False)
            self.predict_button.setEnabled(True)
        except Exception as error:
            self.validation_status.setText(f'VALIDATION FAILED\n{error}')
            QMessageBox.warning(self, 'CSV Validation Error', str(error))

    def change_model_mode(self, *args):
        self.active_mode = self.model_selector.currentData()
        self.model_requirements.setText(
            'Full model: upload all 20,531 expected gene columns.'
            if self.active_mode == 'full' else
            'Compact model: upload exactly the 500 selected genes named in '
            'models/compact_500_metadata.json. Any number of samples >= 1.'
        )
        self.shap_explainer = None
        self.clear_uploaded_data()
        self.file_label.setText('No CSV file selected for this model')
        self.validation_status.setText('Upload a compatible CSV for the selected model.')

    def clear_uploaded_data(self):
        self.validated_data = None
        self.update_uploaded_dashboard()
        self.reset_explanation()
        self.sample_selector.blockSignals(True)
        self.sample_selector.clear()
        self.sample_selector.setEnabled(False)
        self.sample_selector.blockSignals(False)
        self.predict_button.setEnabled(False)
        self.clear_prediction()
        self.preview_table.clear()
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnCount(0)

    def validate_compact_csv(self, path):
        if not COMPACT_METADATA_PATH.is_file():
            raise FileNotFoundError(f'Compact model metadata not found: {COMPACT_METADATA_PATH}')
        with COMPACT_METADATA_PATH.open('r', encoding='utf-8') as f:
            metadata = json.load(f)
        required = metadata.get('feature_names', [])
        if len(required) != 500 or len(set(required)) != 500:
            raise ValueError('Compact metadata must contain 500 unique gene names.')
        data = pd.read_csv(path)
        if 'Unnamed: 0' in data.columns:
            data = data.drop(columns=['Unnamed: 0'])
        if data.empty:
            raise ValueError('CSV must contain at least one sample and all 500 genes.')
        if data.columns.duplicated().any():
            raise ValueError('Duplicate gene column names found.')
        missing = [name for name in required if name not in data.columns]
        extra = [name for name in data.columns if name not in required]
        if missing or extra:
            raise ValueError(
                f'Compact CSV requires exactly the selected 500 genes. '
                f'Missing: {len(missing)} (e.g. {missing[:5]}); '
                f'Unexpected: {len(extra)} (e.g. {extra[:5]}). '
                'Use results/compact_500_one_sample_example.csv as a format example.'
            )
        data = data.loc[:, required].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError('Gene values contain missing, NaN or infinite values.')
        return data

    def clear_prediction(self, *args):
        self.last_prediction = None
        self.last_sample_index = None
        self.reset_explanation()
        self.prediction_result.setText('No prediction yet.')
        for bar in self.score_bars.values():
            bar.setValue(0)
            bar.setFormat('0.0%')

    def load_model(self):
        mode = self.active_mode
        if mode not in self.models:
            path = MODEL_PATH if mode == 'full' else COMPACT_MODEL_PATH
            if not path.is_file():
                raise FileNotFoundError(f'Saved model not found:\n{path}')
            # Only load model files you created or trust.
            self.models[mode] = joblib.load(path)
        return self.models[mode]

    def predict_sample(self):
        if self.validated_data is None:
            QMessageBox.warning(self, 'No data', 'Upload a valid CSV first.')
            return
        index = self.sample_selector.currentIndex()
        if index < 0:
            return
        self.predict_button.setEnabled(False)
        self.reset_explanation()
        self.prediction_result.setText('Running prediction...')
        QApplication.processEvents()
        try:
            model = self.load_model()
            sample = self.validated_data.iloc[[index]]
            predicted = str(model.predict(sample)[0])
            scores = model.predict_proba(sample)[0]
            classes = [str(code) for code in model.classes_]
            if not np.isfinite(scores).all():
                raise ValueError('The model returned invalid prediction scores.')
            self.prediction_result.setText(
                f'{self.model_selector.currentText()}\n'
                f'Sample {index + 1}: {predicted} — '
                f'{CLASS_NAMES.get(predicted, predicted)}\n'
                'Model-estimated class scores (not clinical certainty):'
            )
            self.last_prediction = predicted
            self.last_sample_index = index
            self.explain_button.setEnabled(True)
            self.explanation_status.setText(
                f'Ready to explain Sample {index + 1} ({predicted}).'
            )
            score_map = dict(zip(classes, scores))
            for code, bar in self.score_bars.items():
                value = float(score_map.get(code, 0.0))
                bar.setValue(round(value * 1000))
                bar.setFormat(f'{value * 100:.1f}%')
        except Exception as error:
            self.clear_prediction()
            QMessageBox.critical(self, 'Prediction Error', str(error))
        finally:
            self.predict_button.setEnabled(self.validated_data is not None)

    # ==============================================
    # STEP 31: SHAP EXPLAINABILITY PAGE
    # ==============================================

    def create_explainability_page(self):
        page, layout = self.scroll_page()
        title = QLabel('Explainable AI — SHAP')
        title.setObjectName('pageTitle')
        layout.addWidget(title)
        description = QLabel(
            'Explain the Random Forest prediction for your selected research '
            'sample. Run a prediction first, then generate its SHAP waterfall chart.'
        )
        description.setObjectName('description')
        description.setWordWrap(True)
        layout.addWidget(description)

        panel = QFrame()
        panel.setObjectName('infoPanel')
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(25, 25, 25, 25)
        panel_layout.setSpacing(14)
        self.explanation_status = QLabel('Run a prediction on the Cancer Prediction page first.')
        self.explanation_status.setWordWrap(True)
        panel_layout.addWidget(self.explanation_status)
        self.explain_button = QPushButton('Generate SHAP Explanation')
        self.explain_button.setObjectName('primaryButton')
        self.explain_button.setFixedHeight(48)
        self.explain_button.setEnabled(False)
        self.explain_button.clicked.connect(self.generate_shap)
        panel_layout.addWidget(self.explain_button)
        layout.addWidget(panel)

        self.shap_chart = QLabel('The individual SHAP waterfall chart will appear here.')
        self.shap_chart.setAlignment(Qt.AlignCenter)
        self.shap_chart.setWordWrap(True)
        self.shap_chart.setMinimumHeight(800)
        self.shap_chart.setObjectName('shapChart')
        layout.addWidget(self.shap_chart)
        self.shap_summary = QLabel('')
        self.shap_summary.setWordWrap(True)
        self.shap_summary.setObjectName('workflowText')
        self.shap_summary.hide()
        layout.addWidget(self.shap_summary)
        note = QLabel(
            'SHAP explains how features affect this model output, not biological '
            'causation or clinical significance. The gene_# labels are dataset '
            'feature identifiers. Research and educational use only.'
        )
        note.setObjectName('disclaimer')
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()
        return page

    def reset_explanation(self):
        if not hasattr(self, 'explain_button'):
            return
        self.explain_button.setEnabled(False)
        self.explanation_status.setText(
            'Run a prediction on the Cancer Prediction page first.'
        )
        self.shap_chart.clear()
        self.shap_chart.setText('The individual SHAP waterfall chart will appear here.')
        self.shap_summary.clear()
        self.shap_summary.hide()

    def generate_shap(self):
        if self.validated_data is None or self.last_sample_index is None:
            QMessageBox.warning(self, 'No prediction', 'Run a prediction first.')
            return
        self.explain_button.setEnabled(False)
        self.explanation_status.setText('Computing SHAP explanation. Please wait...')
        QApplication.processEvents()
        fig = None
        try:
            model = self.load_model()
            # Transform using the fitted training-time selectors; do not refit.
            sample = self.validated_data.iloc[[self.last_sample_index]]
            if self.active_mode == 'full':
                variance = model.named_steps['variance']
                selection = model.named_steps['selection']
                forest = model.named_steps['classifier']
                selected = selection.transform(variance.transform(sample))
                names_after_variance = np.asarray(sample.columns)[variance.get_support()]
                selected_names = names_after_variance[selection.get_support()].tolist()
            else:
                forest = model
                selected = sample.to_numpy(dtype=float)
                selected_names = sample.columns.tolist()
            if self.shap_explainer is None:
                self.shap_explainer = shap.TreeExplainer(forest)
            explanation = self.shap_explainer(selected)
            class_index = list(forest.classes_).index(self.last_prediction)
            if explanation.values.ndim == 3:
                one = explanation[0, :, class_index]
            else:
                one = explanation[0]
            one.feature_names = selected_names
            shap.plots.waterfall(one, max_display=15, show=False)
            fig = plt.gcf()
            fig.set_size_inches(11, 7)
            fig.patch.set_facecolor('white')
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=130, bbox_inches='tight')
            pixmap = QPixmap()
            if not pixmap.loadFromData(buffer.getvalue(), 'PNG'):
                raise RuntimeError('Unable to render SHAP chart.')
            self.shap_chart.setPixmap(pixmap.scaledToWidth(850, Qt.SmoothTransformation))
            self.shap_chart.setMinimumHeight(max(800, self.shap_chart.pixmap().height() + 30))
            self.explanation_status.setText(
                f'SHAP explanation generated for Sample {self.last_sample_index + 1} '
                f'— {self.last_prediction} ({CLASS_NAMES[self.last_prediction]}).'
            )
            self.shap_summary.setText(
                'The waterfall starts at the model baseline for the selected class. '
                'Red features increase that class score and blue features decrease it. '
                'Values describe model behaviour, not disease mechanisms.'
            )
            self.shap_summary.show()
        except Exception as error:
            self.explanation_status.setText('SHAP explanation failed.')
            QMessageBox.critical(self, 'SHAP Error', str(error))
        finally:
            if fig is not None:
                plt.close(fig)
            self.explain_button.setEnabled(self.last_sample_index is not None)

    # ==============================================
    # MODEL INFORMATION AND EVALUATION
    # ==============================================

    def create_model_information_page(self):
        page, layout = self.scroll_page()
        heading = QLabel('Model Information & Performance')
        heading.setObjectName('pageTitle')
        layout.addWidget(heading)

        introduction = QLabel(
            'Five-fold stratified cross-validation results from the training partition. '
            'All percentages below come from the model-training notebook.'
        )
        introduction.setObjectName('description')
        introduction.setWordWrap(True)
        layout.addWidget(introduction)

        results = [
            ('Logistic Regression', '99.84%', '0.31%', '99.87%'),
            ('Support Vector Machine', '99.69%', '0.38%', '99.74%'),
            ('Random Forest', '99.69%', '0.38%', '99.74%'),
            ('Neural Network (MLP)', '99.22%', '0.49%', '99.11%'),
        ]
        table = QTableWidget(len(results), 4)
        table.setHorizontalHeaderLabels([
            'Algorithm', 'Mean accuracy', 'Accuracy SD', 'Macro F1'
        ])
        table.setMinimumHeight(245)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        for row, values in enumerate(results):
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(value))
        table.setColumnWidth(0, 250)
        for column in range(1, 4):
            table.setColumnWidth(column, 140)
        layout.addWidget(table)

        conclusion = QLabel(
            'Logistic Regression achieved the highest mean cross-validation macro F1 '
            '(99.87%). The differences are small and do not establish clinical '
            'superiority. The current Prediction and Explainable AI pages still '
            'use the saved Random Forest pipeline.'
        )
        conclusion.setObjectName('workflowText')
        conclusion.setWordWrap(True)
        layout.addWidget(conclusion)

        self.add_result_image(
            layout, 'Cross-Validation Model Comparison',
            BASE_DIR / 'results' / 'model_performance_comparison.png'
        )
        self.add_result_image(
            layout, 'Confusion Matrix Comparison (Held-Out Test Split)',
            BASE_DIR / 'results' / 'confusion_matrix_comparison.png'
        )

        pipeline_title = QLabel('Training and Preprocessing')
        pipeline_title.setObjectName('sectionTitle')
        layout.addWidget(pipeline_title)
        pipeline_text = QLabel(
            'Dataset: TCGA-PANCAN-HiSeq — 801 tumour samples, 20,531 gene features, '
            'five classes (BRCA, COAD, KIRC, LUAD, PRAD).\n\n'
            'Evaluation: stratified 80/20 train/test split; five-fold stratified '
            'cross-validation on the training partition.\n\n'
            'Preprocessing: remove zero-variance features, standardise where '
            'appropriate, select 500 features using ANOVA on training folds.\n\n'
            'Algorithms: Logistic Regression, RBF Support Vector Machine, '
            'Random Forest (200 trees), and MLP neural network.'
        )
        pipeline_text.setObjectName('workflowText')
        pipeline_text.setWordWrap(True)
        layout.addWidget(pipeline_text)

        limitations = QLabel(
            'LIMITATIONS: This dataset contains tumour samples only, not healthy '
            'controls. The system classifies among five known tumour types; it '
            'cannot detect cancer or diagnose a patient. Repeated inspection of '
            'the test set and lack of external validation limit generalisability. '
            'The gene_# labels are anonymous dataset feature IDs.'
        )
        limitations.setObjectName('disclaimer')
        limitations.setWordWrap(True)
        layout.addWidget(limitations)
        layout.addStretch()
        return page

    def add_result_image(self, layout, title, image_path):
        heading = QLabel(title)
        heading.setObjectName('sectionTitle')
        layout.addWidget(heading)
        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)
        image_label.setObjectName('resultImage')
        image = QPixmap(str(image_path))
        if image.isNull():
            image_label.setText(f'Chart not found: {image_path.name}')
            image_label.setMinimumHeight(100)
        else:
            image_label.setPixmap(image.scaledToWidth(850, Qt.SmoothTransformation))
        layout.addWidget(image_label)

    def create_page(self, title, heading_text, description):
        page = BackgroundWidget(BACKGROUND_IMAGE)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(55, 55, 55, 55)
        layout.setSpacing(18)
        heading = QLabel(title)
        heading.setObjectName('pageTitle')
        accent = QFrame()
        accent.setObjectName('accentLine')
        accent.setFixedSize(70, 4)
        welcome = QLabel(heading_text)
        welcome.setObjectName('welcomeTitle')
        welcome.setWordWrap(True)
        details = QLabel(description)
        details.setObjectName('description')
        details.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(accent)
        layout.addSpacing(65)
        layout.addWidget(welcome)
        layout.addWidget(details)
        layout.addStretch()
        return page

    def change_page(self, index):
        self.pages.setCurrentIndex(index)
        for i, button in enumerate(self.nav_buttons):
            button.setProperty('active', i == index)
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def apply_styles(self):
        self.setStyleSheet('''
            QMainWindow { background-color: #0B1120; }
            QWidget { color: #E2E8F0; font-family: "Segoe UI"; font-size: 14px; }
            QWidget#sidebar { background-color: #101B30; }
            QStackedWidget#pageStack { background-color: #0B1120; }
            QWidget#backgroundPage { background: transparent; }
            QLabel { background: transparent; }
            QLabel#logo { color: #38BDF8; font-size: 26px; font-weight: bold; }
            QLabel#subtitle { color: #94A3B8; font-size: 12px; }
            QPushButton#navButton {
                background-color: #1E293B; color: #CBD5E1;
                border: 1px solid #27364F; border-radius: 10px;
                padding: 16px; text-align: left; font-size: 14px;
            }
            QPushButton#navButton:hover {
                background-color: #263F63; color: white; border: 1px solid #38BDF8;
            }
            QPushButton#navButton[active="true"] {
                background-color: #1764B5; color: white;
                border: 1px solid #38BDF8; font-weight: bold;
            }
            QLabel#pageTitle { color: white; font-size: 32px; font-weight: bold; }
            QLabel#description { color: #CBD5E1; font-size: 16px; }
            QFrame#accentLine { background-color: #38BDF8; border: none; border-radius: 2px; }
            QLabel#welcomeTitle { color: white; font-size: 29px; font-weight: bold; }
            QFrame#infoPanel {
                background-color: rgba(15, 30, 52, 215);
                border: 1px solid #365274; border-radius: 15px;
            }
            QScrollArea#dashboardScroll { background: transparent; border: none; }
            QScrollArea#dashboardScroll QWidget#qt_scrollarea_viewport { background: transparent; }
            QWidget#dashboardContent { background: transparent; }
            QFrame#statCard {
                background-color: rgba(18, 38, 65, 210);
                border: 1px solid #365274; border-radius: 14px;
            }
            QLabel#statValue { color: #38BDF8; font-size: 30px; font-weight: bold; }
            QLabel#statLabel { color: white; font-size: 15px; font-weight: bold; }
            QLabel#statDetail { color: #A8B8CC; font-size: 12px; }
            QLabel#sectionTitle { color: #F8FAFC; font-size: 21px; font-weight: bold; }
            QFrame#cancerCard {
                background-color: rgba(22, 48, 79, 215);
                border: 1px solid #375C80; border-radius: 12px;
            }
            QLabel#cancerCode { color: #38BDF8; font-size: 20px; font-weight: bold; }
            QLabel#cancerName { color: white; font-size: 14px; font-weight: bold; }
            QLabel#cancerCount { color: #A8B8CC; font-size: 12px; }
            QLabel#workflowText {
                color: #E2E8F0; font-size: 15px;
                background-color: rgba(15, 30, 52, 190);
                border: 1px solid #365274; border-radius: 12px; padding: 20px;
            }
            QPushButton#primaryButton {
                background-color: #1764B5; color: white;
                border: 1px solid #38BDF8; border-radius: 9px;
                font-size: 14px; font-weight: bold; padding: 9px;
            }
            QPushButton#primaryButton:hover { background-color: #2585DB; }
            QPushButton#primaryButton:disabled {
                background-color: #334155; color: #94A3B8; border: 1px solid #475569;
            }
            QLabel#disclaimer {
                color: #CBD5E1; font-size: 12px;
                background-color: rgba(50, 37, 30, 200);
                border: 1px solid #9A7542; border-radius: 9px; padding: 14px;
            }
            QLabel#resultLabel { color: #FFFFFF; font-size: 17px; font-weight: bold; }
            QComboBox {
                background-color: #1E3A5F; color: white;
                border: 1px solid #38BDF8; border-radius: 7px;
                padding: 9px; min-height: 24px;
            }
            QComboBox QAbstractItemView {
                background-color: #1E293B; color: white;
                selection-background-color: #1764B5;
            }
            QProgressBar {
                background-color: #152840; color: white;
                border: 1px solid #365274; border-radius: 6px;
                min-height: 22px; text-align: center;
            }
            QProgressBar::chunk { background-color: #2386D1; border-radius: 5px; }
            QTableWidget {
                background-color: rgba(15, 30, 52, 225);
                color: #E2E8F0; gridline-color: #365274;
                border: 1px solid #365274; border-radius: 10px;
                selection-background-color: #1764B5;
            }
            QHeaderView::section {
                background-color: #1E3A5F; color: white;
                padding: 8px; border: 1px solid #365274;
            }
            QTableWidget::item { padding: 6px; }
            QLabel#resultImage { background-color: rgba(15,30,52,205); border: 1px solid #365274; border-radius: 10px; padding: 12px; }
            QLabel#shapChart { background-color: rgba(15,30,52,205); border: 1px solid #365274; border-radius: 10px; padding: 12px; }
            QLabel#footer { color: #94A3B8; font-size: 11px; }
        ''')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = CancerClassificationApp()
    window.show()
    sys.exit(app.exec())
