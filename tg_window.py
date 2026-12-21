import asyncio
import json
import logging
import sys
import threading
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QLockFile, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QInputDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from local_assistant import Assistant, CHANNEL, EMOJI, GROUP, LENGTHS, PRIVATE, TONES, VOICE


SETTINGS = Path("dialog_settings.json")
CHECKED = Qt.CheckState.Checked
ROLE = Qt.ItemDataRole.UserRole
STYLE = """
QWidget { color: #202f47; font: 10pt "Segoe UI"; }
QMainWindow, QWidget#main { background: #f0f4fa; }
QFrame#card, QTabWidget::pane { background: white; border: 1px solid #dfe6f0; border-radius: 14px; }
QLabel, QCheckBox, QScrollArea, QWidget#page { background: transparent; border: 0; }
QLabel#title { font-size: 19pt; font-weight: 700; }
QLabel#heading { font-size: 12pt; font-weight: 600; }
QLabel#hint { color: #64758e; }
QLabel#badge { color: #425572; background: #e4ebf6; padding: 6px 12px; border-radius: 12px; }
QPushButton, QComboBox, QSpinBox, QLineEdit, QTextEdit {
    background: white; border: 1px solid #d8e1ee; border-radius: 8px; padding: 7px 10px;
}
QPushButton { background: #f6f9fd; font-weight: 600; padding: 8px 14px; }
QPushButton:hover { background: #e8f0fd; border-color: #9abefa; }
QPushButton#primary { background: #2265de; color: white; border-color: #2265de; }
QPushButton#primary:hover { background: #1754c4; }
QPushButton#danger { background: #fff1ed; border-color: #ffcfc6; color: #ae301f; }
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled, QTextEdit:disabled,
QSpinBox:disabled { background: #f1f4f9; color: #8190a6; border-color: #e6ecf5; }
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QTextEdit:focus { border-color: #4888ed; }
QComboBox QAbstractItemView { background: white; selection-background-color: #e5efff; selection-color: #154eac; }
QListWidget { background: white; border: none; outline: none; }
QListWidget::item { border-radius: 7px; padding: 7px 6px; margin: 1px; }
QListWidget::item:selected { background: #e6efff; color: #194993; }
QListWidget::item:hover:!selected { background: #f1f6fc; }
QListWidget::indicator, QCheckBox::indicator { width: 17px; height: 17px; }
QTabWidget::pane { top: -1px; border-top-left-radius: 0px; }
QTabBar::tab { background: transparent; color: #60728b; padding: 10px 14px; font-weight: 600; }
QTabBar::tab:selected { background: white; color: #185dcc; border-radius: 8px; }
QScrollBar:vertical { width: 9px; background: transparent; }
QScrollBar::handle:vertical { background: #cdd8e6; border-radius: 4px; min-height: 32px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


def app_image():
    image = QImage(128, 128, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    paint = QPainter(image)
    paint.setRenderHint(QPainter.RenderHint.Antialiasing)
    paint.setPen(Qt.PenStyle.NoPen)
    paint.setBrush(QColor("#2265de"))
    paint.drawRoundedRect(0, 0, 128, 128, 32, 32)
    paint.setBrush(QColor("white"))
    paint.drawRoundedRect(21, 28, 86, 62, 22, 22)
    tail = QPainterPath()
    tail.moveTo(40, 85)
    tail.lineTo(39, 105)
    tail.lineTo(67, 85)
    paint.drawPath(tail)
    paint.setBrush(QColor("#2265de"))
    for x in (40, 58, 76):
        paint.drawEllipse(x, 53, 12, 12)
    paint.end()
    return image


def label(text, style=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(style)
    return widget


def button(text, callback, style=""):
    widget = QPushButton(text)
    widget.setObjectName(style)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.clicked.connect(callback)
    return widget


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(10)
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


def editor(placeholder, height=0):
    widget = QTextEdit()
    widget.setPlaceholderText(placeholder)
    widget.setAcceptRichText(False)
    if height:
        widget.setFixedHeight(height)
    return widget


def combo(options):
    box = QComboBox()
    box.addItems(list(options))
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    box.setMinimumContentsLength(8)
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    return box


def page():
    widget = QWidget()
    widget.setObjectName("page")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(20, 16, 20, 18)
    layout.setSpacing(10)
    return widget, layout


class Window(QMainWindow):
    update_ui = Signal(str, object)

    def __init__(self, credentials):
        super().__init__()
        self.setWindowTitle("Диалоги • Telegram")
        self.setWindowIcon(QIcon(QPixmap.fromImage(app_image())))
        self.resize(1060, 760)
        self.setMinimumSize(900, 600)
        self.saved = {}
        self.account = None
        self.drafts = {}
        self.current_key = None
        self.running = self.loading = self.closing = False
        self.busy = set()
        self.loop = asyncio.new_event_loop()
        self.engine = Assistant(credentials, self.update_ui.emit)
        self.update_ui.connect(self.handle, Qt.ConnectionType.QueuedConnection)
        self.worker = threading.Thread(target=self.worker_main, daemon=True)
        self.worker.start()
        self.build()
        try:
            if SETTINGS.exists():
                self.saved = json.loads(SETTINGS.read_text("utf-8"))
                self.restore()
        except (OSError, ValueError, TypeError, AttributeError):
            self.saved = {}
            self.notice("Не удалось прочитать файл настроек. Выбраны исходные значения.", True)
        self.submit("models_list")

    def worker_main(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        tasks = asyncio.all_tasks(self.loop)
        for task in tasks:
            task.cancel()
        self.loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        self.loop.close()

    def submit(self, name, *args):
        if name in self.busy:
            return
        self.busy.add(name)
        self.controls()
        asyncio.run_coroutine_threadsafe(self.engine.perform(name, *args), self.loop)

    def build(self):
        main = QWidget()
        main.setObjectName("main")
        self.setCentralWidget(main)
        outer = QVBoxLayout(main)
        outer.setContentsMargins(22, 17, 22, 13)
        outer.setSpacing(14)
        logo = QLabel()
        logo.setPixmap(self.windowIcon().pixmap(43, 43))
        self.badge = label("Остановлен", "badge")
        self.save_btn = button("Сохранить", lambda: self.save())
        self.start_btn = button("Запустить", self.toggle, "primary")
        self.start_btn.setMinimumWidth(140)
        outer.addLayout(row(logo, label("Диалоги", "title"), self.badge, None, self.save_btn, self.start_btn))
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self.sidebar(), 35)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.settings_page(), "Настройки")
        self.tabs.addTab(self.drafts_page(), "Черновики")
        self.tabs.addTab(self.preview_page(), "Проба стиля")
        self.log = QListWidget()
        self.tabs.addTab(self.log, "События")
        body.addWidget(self.tabs, 65)
        outer.addLayout(body, 1)
        self.status = label("Загружаю модели Ollama…", "hint")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer.addLayout(row(self.status, label("Ollama   •   на этом ПК", "hint")))

    def sidebar(self):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)
        self.count = label("Выбрано 0", "hint")
        layout.addLayout(row(label("Переписки", "heading"), None, self.count))
        self.account_name = label("Telegram не подключён", "hint")
        self.account_name.setWordWrap(True)
        layout.addWidget(self.account_name)
        self.connect_btn = button("Подключить Telegram", self.connect_telegram, "primary")
        layout.addWidget(self.connect_btn)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Имя, @username или ID")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        self.category = combo(["Все переписки", PRIVATE, GROUP, CHANNEL, "Только выбранные"])
        self.category.currentIndexChanged.connect(self.filter)
        layout.addWidget(self.search)
        layout.addWidget(self.category)
        self.info = label("При первом подключении окна войдите по номеру и коду Telegram. "
                          "Сохранённые переписки появятся после входа в тот же аккаунт.\n\n"
                          "Помощник реагирует на новые входящие сообщения после запуска.", "hint")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.chats = QListWidget()
        self.chats.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chats.setIconSize(QSize(32, 32))
        self.chats.itemChanged.connect(self.changed)
        self.chats.itemClicked.connect(self.click_item)
        layout.addWidget(self.chats, 1)
        self.clear = button("Снять выбор", self.clear_selection)
        self.latest = button("Черновик по последнему", self.latest_message)
        self.latest.setToolTip("Выделите отмеченный чат. Ответ на последнее сообщение попадёт в черновики без отправки.")
        layout.addLayout(row(self.clear, self.latest, None))
        return card

    def settings_page(self):
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setStyleSheet("QScrollArea { background: white; border: none; }")
        self.form, layout = page()
        area.setWidget(self.form)
        self.model = combo([])
        self.model.currentTextChanged.connect(self.model.setToolTip)
        self.model.setPlaceholderText("Выберите модель")
        self.refresh = button("Обновить", lambda: self.submit("models_list"))
        layout.addWidget(label("Локальная модель", "heading"))
        layout.addLayout(row(self.model, self.refresh))
        self.fields = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        for index, (key, title, options) in enumerate((
            ("tone", "Стиль общения", TONES), ("length", "Длина ответа", LENGTHS),
            ("voice", "От первого лица", VOICE), ("emoji", "Эмодзи", EMOJI),
        )):
            box = self.fields[key] = combo(options)
            y, x = index // 2 * 2, index % 2
            grid.addWidget(label(title, "hint"), y, x)
            grid.addWidget(box, y + 1, x)
        layout.addLayout(grid)
        layout.addWidget(label("Свои пожелания и примеры фраз", "hint"))
        self.notes = editor("Например, пиши на «ты», без точек в конце. Обычно я говорю «давай ближе к вечеру» или «а что там в итоге?»", 80)
        layout.addWidget(self.notes)
        layout.addWidget(label("Новые сообщения", "heading"))
        self.mode = combo(["Черновики — отправляю вручную", "Автоответ — отправлять без проверки"])
        self.mode.currentIndexChanged.connect(self.mode_note)
        layout.addWidget(self.mode)
        self.mentions = QCheckBox("В группах отвечать только на упоминания и ответы мне")
        self.mentions.setChecked(True)
        layout.addWidget(self.mentions)
        self.context, self.delay = QSpinBox(), QSpinBox()
        self.context.setRange(0, 40)
        self.context.setValue(12)
        self.context.setSuffix(" сообщ.")
        self.delay.setRange(0, 120)
        self.delay.setValue(5)
        self.delay.setSuffix(" сек.")
        layout.addLayout(row(label("История", "hint"), self.context, None, label("Пауза", "hint"), self.delay))
        self.warning = label("", "hint")
        self.warning.setWordWrap(True)
        layout.addWidget(self.warning)
        self.mode_note()
        layout.addStretch()
        return area

    def mode_note(self):
        auto = self.mode.currentIndex() == 1
        if not self.loading and not self.running:
            self.start_btn.setText("Запустить автоответ" if auto else "Запустить черновики")
        self.warning.setStyleSheet("color: #ac4c12;" if auto else "")
        self.warning.setText(
            "После запуска ответы и комментарии будут уходить от вашего аккаунта без подтверждения."
            if auto else "Автоотправка отключена. Для отправки без проверки выберите «Автоответ» выше."
        )

    def drafts_page(self):
        widget, layout = page()
        self.inbox = QListWidget()
        self.inbox.setMaximumHeight(160)
        self.inbox.currentItemChanged.connect(self.pick_draft)
        layout.addWidget(self.inbox)
        self.source = editor("Новые сообщения из выбранных переписок появятся здесь.", 110)
        self.source.setReadOnly(True)
        layout.addWidget(self.source)
        layout.addWidget(label("Ваш ответ", "heading"))
        self.answer = editor("Перед отправкой текст можно изменить.")
        self.answer.textChanged.connect(self.edit_draft)
        layout.addWidget(self.answer, 1)
        self.retry = button("Другой вариант", lambda: self.submit("rewrite", self.current_key))
        self.skip = button("Пропустить", lambda: self.submit("skip", self.current_key))
        self.send = button("Отправить", self.send_draft, "primary")
        layout.addLayout(row(self.retry, self.skip, None, self.send))
        return widget

    def preview_page(self):
        widget, layout = page()
        layout.addWidget(label("Пример разговора", "heading"))
        description = label("Введите реплику собеседника и посмотрите, как ответит выбранная модель. "
                            "Для этого Telegram не нужен. При работающем помощнике сначала нажмите «Остановить».", "hint")
        description.setWordWrap(True)
        layout.addWidget(description)
        self.example = editor("Например, как у тебя день прошёл? Я сегодня только к вечеру освободился", 120)
        layout.addWidget(self.example)
        self.try_btn = button("Получить пример", self.try_style, "primary")
        layout.addLayout(row(self.try_btn, None))
        layout.addWidget(label("Ответ модели", "heading"))
        self.result = editor("Здесь будет пример ответа.")
        self.result.setReadOnly(True)
        layout.addWidget(self.result, 1)
        return widget

    def controls(self):
        locked = self.running or self.loading
        connecting = bool(self.busy & {"connect", "login"})
        model_busy = bool(self.busy & {"preview", "models_list"})
        editing = bool(self.busy & {"send", "rewrite", "skip"})
        self.form.setEnabled(not locked and not model_busy)
        self.try_btn.setEnabled(not model_busy and not locked)
        self.try_btn.setText("Генерация…" if "preview" in self.busy else "Получить пример")
        self.connect_btn.setEnabled(not locked and not connecting)
        self.connect_btn.setText("Подключаю…" if connecting else
                                 "Обновить переписки" if self.account else "Подключить Telegram")
        self.chats.setEnabled(not connecting)
        self.latest.setVisible(self.running)
        self.latest.setEnabled("latest" not in self.busy)
        self.clear.setVisible(not self.running)
        self.clear.setEnabled(not locked and bool(self.account) and not connecting)
        self.start_btn.setEnabled(not connecting and not model_busy and "stop" not in self.busy)
        self.start_btn.setText("Остановить" if locked else
                               "Запустить автоответ" if self.mode.currentIndex() else "Запустить черновики")
        self.start_btn.setObjectName("danger" if locked else "primary")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.badge.setText("Загрузка модели…" if self.loading else
                           "Автоответ" if self.running and self.mode.currentIndex() else
                           "Черновики" if self.running else "Остановлен")
        self.inbox.setEnabled(not editing)
        editable = self.current_key in self.drafts and not editing
        for widget in (self.answer, self.retry, self.skip, self.send):
            widget.setEnabled(editable)

    def preferences(self):
        data = {key: box.currentText() for key, box in self.fields.items()}
        data.update(model=self.model.currentData() or self.saved.get("model", ""),
                    notes=self.notes.toPlainText().strip(), mentions=self.mentions.isChecked(),
                    context=self.context.value(), delay=self.delay.value())
        return data

    def restore(self):
        for key, box in self.fields.items():
            box.setCurrentText(self.saved.get(key, box.currentText()))
        self.notes.setPlainText(self.saved.get("notes", ""))
        self.mentions.setChecked(self.saved.get("mentions", True))
        self.context.setValue(self.saved.get("context", 12))
        self.delay.setValue(self.saved.get("delay", 5))

    def selected(self):
        return {self.chats.item(i).data(ROLE)[0] for i in range(self.chats.count())
                if self.chats.item(i).checkState() == CHECKED}

    def save(self, announce=True):
        self.saved.update(self.preferences())
        if self.account:
            self.saved["account"] = self.account
            self.saved["ids"] = sorted(self.selected())
        try:
            temp = SETTINGS.with_suffix(".tmp")
            temp.write_text(json.dumps(self.saved, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(SETTINGS)
            if announce:
                self.notice("Настройки сохранены. Автоответ включается вручную при каждом открытии.")
        except OSError:
            self.notice("Не удалось сохранить настройки. Проверьте доступ к папке программы.", True)

    def connect_telegram(self):
        self.notice("Подключаю Telegram…")
        self.submit("connect")

    def populate(self, data):
        account, name, rows = data
        keep = self.selected() if account == self.account else (
            set(self.saved.get("ids", [])) if self.saved.get("account") == account else set()
        )
        self.account = account
        self.account_name.setText(f"{name}   •   {len(rows)} переписок")
        self.connect_btn.setText("Обновить переписки")
        self.chats.blockSignals(True)
        self.chats.clear()
        icons = {}
        for chat_id, title, kind, username in rows:
            normalized = " ".join(title.split())
            subtitle = kind + (f"   @{username}" if username else "")
            item = QListWidgetItem(f"{normalized}\n{subtitle}")
            item.setData(ROLE, (chat_id, kind, f"{normalized} @{username or ''} {chat_id}".casefold()))
            item.setToolTip(f"{normalized} · {chat_id}")
            item.setCheckState(CHECKED if chat_id in keep else Qt.CheckState.Unchecked)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            initial = normalized[:1].upper()
            if (initial, kind) not in icons:
                pix = QPixmap(64, 64)
                pix.fill(Qt.GlobalColor.transparent)
                paint = QPainter(pix)
                paint.setRenderHint(QPainter.RenderHint.Antialiasing)
                paint.setPen(Qt.PenStyle.NoPen)
                paint.setBrush(QColor({PRIVATE: "#447ae0", GROUP: "#238777", CHANNEL: "#8561c9"}[kind]))
                paint.drawEllipse(0, 0, 64, 64)
                paint.setPen(QColor("#ffffff"))
                paint.setFont(QFont("Segoe UI", 19, QFont.Weight.DemiBold))
                paint.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, initial)
                paint.end()
                icons[initial, kind] = QIcon(pix)
            item.setIcon(icons[initial, kind])
            self.chats.addItem(item)
        self.chats.blockSignals(False)
        self.changed()
        self.notice("Telegram подключён. Проверьте выбор переписок и режим отправки, затем нажмите кнопку запуска.")

    def click_item(self, item):
        if not self.loading and not self.running:
            item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == CHECKED else CHECKED)

    def latest_message(self):
        item = self.chats.currentItem()
        if not item or item.isHidden() or item.checkState() != CHECKED:
            self.notice("Выделите слева одну из отмеченных переписок.", True)
            return
        self.tabs.setCurrentIndex(1)
        self.notice("Проверяю последнее сообщение…")
        self.submit("latest", item.data(ROLE)[0])

    def clear_selection(self):
        self.chats.blockSignals(True)
        for i in range(self.chats.count()):
            self.chats.item(i).setCheckState(Qt.CheckState.Unchecked)
        self.chats.blockSignals(False)
        self.changed()

    def changed(self):
        self.count.setText(f"Выбрано {len(self.selected())}")
        self.filter()

    def filter(self):
        search = self.search.text().strip().casefold()
        category = self.category.currentIndex()
        found = False
        for i in range(self.chats.count()):
            item = self.chats.item(i)
            _, kind, words = item.data(ROLE)
            match = category == 0 or kind == self.category.currentText() or category == 4 and item.checkState() == CHECKED
            visible = match and search in words
            item.setHidden(not visible)
            found |= visible
        if self.account:
            self.info.setText("Переписок по этому фильтру нет.")
            self.info.setVisible(not found)

    def toggle(self):
        if self.loading or self.running:
            self.submit("stop")
            return
        if not self.account or not self.selected():
            self.notice("Подключите Telegram и отметьте хотя бы одну переписку слева.", True)
            return
        if not self.model.currentData():
            self.notice("Сначала выберите локальную модель Ollama.", True)
            return
        self.save(False)
        self.loading = True
        self.notice("Загружаю модель в память…")
        self.submit("start", dict(self.preferences(), ids=self.selected(), auto=bool(self.mode.currentIndex())))

    def try_style(self):
        text = self.example.toPlainText().strip()
        if not self.model.currentData() or not text:
            self.notice("Выберите модель и введите реплику собеседника.", True)
            return
        self.result.clear()
        self.notice("Готовлю пример без отправки в Telegram…")
        self.submit("preview", self.preferences(), text[:2200])

    def pick_draft(self, item):
        self.current_key = tuple(item.data(ROLE)) if item else None
        original, text = self.drafts.get(self.current_key, ("", ""))
        self.source.setPlainText(original)
        self.answer.setPlainText(text)
        self.controls()

    def edit_draft(self):
        if self.current_key in self.drafts:
            self.drafts[self.current_key] = (self.source.toPlainText(), self.answer.toPlainText())

    def send_draft(self):
        text = self.answer.toPlainText().strip()
        if not text or len(text.encode("utf-16-le")) > 8192:
            self.notice("Проверьте длину ответа. Telegram принимает до 4096 символов.", True)
            return
        self.submit("send", self.current_key, text)

    def put_draft(self, data):
        key, title, original, text = data
        is_new = key not in self.drafts
        self.drafts[key] = (original, text)
        if is_new:
            item = QListWidgetItem(f"{datetime.now():%H:%M}   {title}    ·    {' '.join(original.split())[:70]}")
            item.setData(ROLE, key)
            item.setToolTip(f"{title} · {key[0]}")
            self.inbox.addItem(item)
            if self.current_key is None:
                self.inbox.setCurrentItem(item)
        elif key == self.current_key:
            self.pick_draft(self.inbox.currentItem())
        self.tabs.setTabText(1, f"Черновики  ({len(self.drafts)})")
        self.notice(f"{title} · черновик готов")

    def remove_draft(self, key):
        self.drafts.pop(key, None)
        for i in range(self.inbox.count()):
            if tuple(self.inbox.item(i).data(ROLE)) == key:
                self.inbox.takeItem(i)
                break
        self.tabs.setTabText(1, f"Черновики  ({len(self.drafts)})" if self.drafts else "Черновики")

    def notice(self, text, error=False):
        self.status.setText(" ".join(text.split()))
        self.status.setToolTip(text)
        self.status.setStyleSheet("color: #b43122;" if error else "")
        self.log.insertItem(0, f"{datetime.now():%H:%M:%S}    {text}")
        if error:
            self.log.item(0).setForeground(QColor("#b43122"))
        if self.log.count() > 200:
            self.log.takeItem(200)

    @Slot(str, object)
    def handle(self, event, data):
        if self.closing:
            return
        if event == "done":
            self.busy.discard(data)
            if data == "start":
                self.loading = False
        elif event in ("error", "status"):
            self.notice(data, event == "error")
        elif event == "models":
            preferred = self.model.currentData() or self.saved.get("model", "qwen3.5:9b")
            self.model.clear()
            for name, size in data.items():
                self.model.addItem(f"{name}   ·   {size:g} ГБ", name)
            if data:
                self.model.setCurrentIndex(max(0, self.model.findData(preferred)))
                self.notice(f"Локальных моделей найдено {len(data)}")
            else:
                self.notice("Ollama не нашла локальных моделей.", True)
        elif event == "auth":
            prompt = {"phone": "Номер телефона с кодом страны", "code": "Код из Telegram",
                      "password": "Пароль двухэтапной проверки"}[data]
            mode = QLineEdit.EchoMode.Normal if data == "phone" else QLineEdit.EchoMode.Password
            value, ok = QInputDialog.getText(self, "Подключение Telegram", prompt, mode)
            if ok and value:
                self.submit("login", data, value)
            else:
                self.notice("Вход в Telegram отменён.")
        elif event == "dialogs":
            self.populate(data)
        elif event == "offline":
            self.save(False)
            self.account = None
            self.chats.clear()
            self.count.setText("Выбрано 0")
            self.connect_btn.setText("Подключить Telegram")
            self.account_name.setText("Telegram отключён")
            self.info.setText(data)
            self.info.show()
            self.notice(data, True)
        elif event == "preview":
            self.result.setPlainText(data)
            self.notice("Пример готов. Сообщения в Telegram не отправлялись.")
        elif event == "running":
            self.running, self.loading = True, False
            self.tabs.setCurrentIndex(3 if self.mode.currentIndex() else 1)
            mode = "Автоответ" if self.mode.currentIndex() else "Черновики без автоотправки"
            group = "только обращения в группах" if self.mentions.isChecked() else "все сообщения в группах"
            self.notice(f"{mode} · {group} · ожидаю новые входящие")
        elif event == "stopped":
            self.running = self.loading = False
            self.drafts.clear()
            self.inbox.clear()
            self.tabs.setTabText(1, "Черновики")
            self.tabs.setCurrentIndex(0)
            self.notice("Помощник остановлен. Новые сообщения не обрабатываются.")
        elif event == "draft":
            self.put_draft(data)
        elif event == "remove":
            self.remove_draft(data)
        self.controls()

    def closeEvent(self, event):
        self.closing = True
        self.save(False)
        shutdown = asyncio.run_coroutine_threadsafe(self.engine.shutdown(), self.loop)
        try:
            shutdown.result(timeout=3)
        except Exception as exc:
            logging.warning("Завершение Telegram: %s", type(exc).__name__)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.worker.join(timeout=1)
        event.accept()


def run_window(*credentials):
    app = QApplication(sys.argv[:1])
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    lock = QLockFile(str(Path("logs/window.lock").resolve()))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.information(None, "Диалоги", "Окно помощника уже открыто.")
        return 0
    window = Window(credentials)
    window.show()
    return app.exec()
