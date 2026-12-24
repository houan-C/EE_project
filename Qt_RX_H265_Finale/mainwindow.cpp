#include "mainwindow.h"

#include <QCoreApplication>
#include <QDebug>
#include <QEvent>
#include <QFileInfo>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QImage>
#include <QJsonDocument>
#include <QProcessEnvironment>
#include <QSerialPortInfo>
#include <QStandardPaths>
#include <QStyle>
#include <QVBoxLayout>
#include <QtEndian>

// ============================================================================
//  設定：換電腦時只需要看這裡
// ============================================================================
namespace Config {
// 跑 bridge 的 Python（要裝有 av、opencv-python、cryptography、pyserial、torch、tensorrt）。
// 尋找順序：環境變數 RX_PYTHON → 下面這個路徑 → PATH 裡的 python
const QString PYTHON =
    "c:/Users/hoanc/AppData/Local/Programs/Python/Python311/python.exe";
const QString BRIDGE = "rx_bridge_finale.py";
const QString SIM_LINK = "udp:5500"; // FINALE/sim_tx.py 預設的 UDP 埠
const quint16 VID_SILABS = 0x10C4;   // RX 板上的 CP210x USB 轉序列晶片
} // namespace Config

static QString findPython() {
    const QString env = qEnvironmentVariable("RX_PYTHON");
    if (!env.isEmpty())
        return env;
    if (QFileInfo::exists(Config::PYTHON))
        return Config::PYTHON;
    for (const char *name : {"python", "python3"}) {
        const QString p = QStandardPaths::findExecutable(name);
        if (!p.isEmpty())
            return p;
    }
    return Config::PYTHON;
}

static QString findBridge() {
    const QString beside = QCoreApplication::applicationDirPath() + "/" + Config::BRIDGE;
    if (QFileInfo::exists(beside))
        return beside;
    return QString(RX_SOURCE_DIR) + "/" + Config::BRIDGE;
}

// ============================================================================
//  Design Tokens
// ============================================================================
namespace Styles {
const QString BG_DARK   = "#0A0D14";
const QString CARD_BG   = "#12161F";
const QString ACCENT    = "#58A6FF";
const QString SUCCESS   = "#3FB950";
const QString DANGER    = "#FF4C4C";
const QString CYAN      = "#39D0D8";
const QString TEXT_MAIN = "#C9D1D9";
const QString TEXT_DIM  = "#6E7681";
const QString BORDER    = "#21262D";
const QString PURPLE    = "#D2A8FF";
const QString AMBER     = "#F0A737";

const QString MAIN_QSS =
    QString(
        /* Window */
        "QMainWindow { background-color: %1; }"

        /* Generic label */
        "QLabel { color: %2; font-family: 'Segoe UI', 'Microsoft JhengHei UI', 'Noto Sans CJK TC', sans-serif; }"
        "QToolTip { color: %2; background-color: %3; border: 1px solid #30363D; }"

        /* Cards */
        "QFrame#Card {"
        "  background-color: %3;"
        "  border: 1px solid %4;"
        "  border-radius: 14px;"
        "}"
        "QFrame#Video {"
        "  background: #000000;"
        "  border: 1px solid #1C2128;"
        "  border-radius: 14px;"
        "}"

        /* Default button (blue accent) */
        "QPushButton {"
        "  background-color: %5;"
        "  color: white;"
        "  border-radius: 8px;"
        "  padding: 10px 16px;"
        "  font-weight: 700;"
        "  font-size: 12px;"
        "  letter-spacing: 0.5px;"
        "  border: none;"
        "}"
        "QPushButton:hover { background-color: #79C0FF; }"
        "QPushButton:pressed { background-color: #388BFD; }"

        /* Stop / Terminate button */
        "QPushButton#StopBtn { background-color: %6; }"
        "QPushButton#StopBtn:hover { background-color: #FF7070; }"

        /* Toggle ON — green (SR) / cyan (RIFE) */
        "QPushButton#ToggleSR { background-color: %7; color: #0D1117; }"
        "QPushButton#ToggleSR:hover { background-color: #56D364; }"
        "QPushButton#ToggleRIFE { background-color: %9; color: #0D1117; }"
        "QPushButton#ToggleRIFE:hover { background-color: #5CE8F0; }"

        /* 雙畫面 ON — blue；雙畫面時兩個模型鎖定為開 */
        "QPushButton#ToggleDual { background-color: %5; color: #0D1117; }"
        "QPushButton#ToggleDual:hover { background-color: #79C0FF; }"
        "QPushButton#ToggleSR:disabled { background-color: #1F5C2B; color: %2; }"
        "QPushButton#ToggleRIFE:disabled { background-color: #1D666B; color: %2; }"

        /* Toggle OFF / 未載入 — dim */
        "QPushButton#ToggleOff {"
        "  background-color: #21262D;"
        "  color: %8;"
        "  border: 1px solid #30363D;"
        "}"
        "QPushButton#ToggleOff:hover { background-color: #2D333B; }"

        /* 小按鈕：語言、重新掃描 */
        "QPushButton#Ghost {"
        "  background: transparent;"
        "  border: 1px solid %4;"
        "  color: %2;"
        "}"
        "QPushButton#Ghost:hover { background-color: #21262D; }"
        "QPushButton#Ghost:disabled { color: #30363D; }"

        /* ComboBox */
        "QComboBox {"
        "  background-color: %3;"
        "  color: %2;"
        "  border: 1px solid #30363D;"
        "  border-radius: 8px;"
        "  padding: 7px 12px;"
        "}"
        "QComboBox:disabled { color: %8; }"
        "QComboBox::drop-down { border: none; }"
        "QComboBox QAbstractItemView {"
        "  background-color: %3;"
        "  color: %2;"
        "  selection-background-color: %5;"
        "}")
        .arg(BG_DARK, TEXT_MAIN, CARD_BG, BORDER,   // 1-4
             ACCENT, DANGER, SUCCESS, TEXT_DIM,     // 5-8
             CYAN);                                 // 9

QString section(int spacing10) {
    return QString("color: %1; font-size: 10px; font-weight: 700; letter-spacing: %2px;")
        .arg(TEXT_DIM).arg(spacing10 / 10.0);
}
} // namespace Styles

// 換 objectName 後要重新套用 QSS
static void setRole(QWidget *w, const QString &name) {
    if (w->objectName() == name)
        return;
    w->setObjectName(name);
    w->style()->unpolish(w);
    w->style()->polish(w);
}

// ============================================================================
//  InfoCard  —  small telemetry card
// ============================================================================
class InfoCard : public QFrame {
public:
    QLabel *titleLbl;
    QLabel *valLbl;
    QLabel *unitLbl;

    explicit InfoCard(const QString &unit) {
        setObjectName("Card");
        auto layout = new QVBoxLayout(this);
        layout->setContentsMargins(14, 10, 8, 10);
        layout->setSpacing(2);

        titleLbl = new QLabel();
        titleLbl->setStyleSheet(Styles::section(12));
        layout->addWidget(titleLbl);

        auto row = new QHBoxLayout();
        row->setSpacing(6);
        valLbl = new QLabel("-");
        valLbl->setStyleSheet(
            QString("color: %1; font-size: 20px; font-weight: 700; font-family: 'Consolas';")
                .arg(Styles::PURPLE));
        row->addWidget(valLbl);

        unitLbl = new QLabel(unit);
        unitLbl->setStyleSheet(
            QString("color: %1; font-size: 11px; margin-top: 5px;").arg(Styles::TEXT_DIM));
        row->addWidget(unitLbl);
        row->addStretch();
        layout->addLayout(row);
    }
    void set(const QString &val, const QString &unit) {
        valLbl->setText(val);
        unitLbl->setText(unit);
    }
};

// ============================================================================
//  InfoRow  —  一行「標題  數值  補充」，發送模式 / FEC / 佇列共用一張卡片
// ============================================================================
class InfoRow : public QWidget {
public:
    QLabel *titleLbl;
    QLabel *valLbl;
    QLabel *unitLbl;

    InfoRow() {
        auto row = new QHBoxLayout(this);
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(8);
        titleLbl = new QLabel();
        titleLbl->setFixedWidth(66);
        titleLbl->setStyleSheet(Styles::section(8));
        valLbl = new QLabel();
        valLbl->setStyleSheet(
            QString("color: %1; font-size: 12px; font-weight: 700;").arg(Styles::CYAN));
        unitLbl = new QLabel();
        unitLbl->setStyleSheet(
            QString("color: %1; font-size: 11px;").arg(Styles::TEXT_DIM));
        row->addWidget(titleLbl);
        row->addWidget(valLbl);
        row->addStretch();
        row->addWidget(unitLbl);
    }
    void set(const QString &val, const QString &unit) {
        valLbl->setText(val);
        unitLbl->setText(unit);
    }
};

// ============================================================================
//  MainWindow
// ============================================================================
MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent) {
    setupUi();
    setupStyles();
    refreshPorts();
    updateUI();
}

MainWindow::~MainWindow() { stopMission(); }

QString MainWindow::tr2(const char *en, const char *zh) const {
    return QString::fromUtf8(m_isEnglish ? en : zh);
}

void MainWindow::setupUi() {
    auto central    = new QWidget();
    setCentralWidget(central);
    auto mainLayout = new QVBoxLayout(central);
    mainLayout->setContentsMargins(24, 14, 24, 14);
    mainLayout->setSpacing(12);

    // ── Header ───────────────────────────────────────────────────────────────
    auto header = new QHBoxLayout();
    header->setSpacing(10);

    m_logoMain = new QLabel();
    m_logoMain->setStyleSheet(
        QString("color: %1; font-size: 22px; font-weight: 800; letter-spacing: -0.5px;")
            .arg(Styles::ACCENT));
    m_logoSub = new QLabel();
    m_logoSub->setStyleSheet(
        QString("color: %1; font-size: 22px; font-weight: 300;").arg(Styles::TEXT_MAIN));
    header->addWidget(m_logoMain);
    header->addWidget(m_logoSub);

    m_langBtn = new QPushButton("🌐 EN / 中");
    m_langBtn->setObjectName("Ghost");
    m_langBtn->setFixedHeight(36);
    connect(m_langBtn, &QPushButton::clicked, this, &MainWindow::toggleLanguage);
    header->addSpacing(8);
    header->addWidget(m_langBtn);
    header->addStretch();

    m_statusLabel = new QLabel();
    header->addWidget(m_statusLabel);
    mainLayout->addLayout(header);

    auto divider = new QFrame();
    divider->setFrameShape(QFrame::HLine);
    divider->setStyleSheet(QString("background: %1; border: none; max-height: 1px;")
                               .arg(Styles::BORDER));
    mainLayout->addWidget(divider);

    // ── Content area ─────────────────────────────────────────────────────────
    auto content = new QHBoxLayout();
    content->setSpacing(20);

    // ── Left: Video feed ─────────────────────────────────────────────────────
    auto leftSide = new QVBoxLayout();
    m_feedLabel = new QLabel();
    m_feedLabel->setStyleSheet(Styles::section(15));
    m_feedLabel->setFixedHeight(16);
    leftSide->setSpacing(9);
    leftSide->addWidget(m_feedLabel);

    // 雙畫面時的左右標題（各佔一半，對齊下方兩個畫面）
    m_dualHeader = new QWidget();
    auto dualLayout = new QHBoxLayout(m_dualHeader);
    dualLayout->setContentsMargins(5, 0, 5, 0);
    dualLayout->setSpacing(12);
    m_rawLabel = new QLabel();
    m_aiSideLabel = new QLabel();
    for (QLabel *l : {m_rawLabel, m_aiSideLabel}) {
        l->setAlignment(Qt::AlignCenter);
        l->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
        dualLayout->addWidget(l, 1);
    }
    m_dualHeader->hide();
    leftSide->addWidget(m_dualHeader);

    auto videoContainer = new QFrame();
    videoContainer->setObjectName("Video");
    videoContainer->setMinimumSize(720, 405); // 16:9
    auto videoLayout = new QVBoxLayout(videoContainer);
    videoLayout->setContentsMargins(5, 5, 5, 5);
    m_videoLabel = new QLabel();
    m_videoLabel->setAlignment(Qt::AlignCenter);
    m_videoLabel->setWordWrap(true);
    m_videoLabel->setTextFormat(Qt::PlainText);
    m_videoLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    m_videoLabel->setStyleSheet(
        QString("color: %1; font-size: 13px;").arg(Styles::TEXT_DIM));
    m_videoLabel->installEventFilter(this); // 影像區大小改變時通知 bridge
    videoLayout->addWidget(m_videoLabel);
    leftSide->addWidget(videoContainer, 1);
    content->addLayout(leftSide, 1);

    // ── Right: Telemetry & Controls ──────────────────────────────────────────
    auto rightPanel = new QWidget();
    rightPanel->setFixedWidth(336);
    auto rightSide = new QVBoxLayout(rightPanel);
    rightSide->setContentsMargins(0, 0, 0, 0);
    rightSide->setSpacing(9);

    m_telLabel = new QLabel();
    m_telLabel->setStyleSheet(Styles::section(15));
    m_telLabel->setFixedHeight(16);
    rightSide->addWidget(m_telLabel);

    auto grid = new QGridLayout();
    grid->setSpacing(9);
    grid->setColumnStretch(0, 1);
    grid->setColumnStretch(1, 1);
    m_fpsCard     = new InfoCard("FPS");
    m_rssiCard    = new InfoCard("dBm");
    m_successCard = new InfoCard("FRM");
    m_rateCard    = new InfoCard("%");
    m_modeRow     = new InfoRow();
    m_fecRow      = new InfoRow();
    m_queueRow    = new InfoRow();
    grid->addWidget(m_fpsCard,     0, 0);
    grid->addWidget(m_rssiCard,    0, 1);
    grid->addWidget(m_successCard, 1, 0);
    grid->addWidget(m_rateCard,    1, 1);
    auto detailCard   = new QFrame();
    detailCard->setObjectName("Card");
    auto detailLayout = new QVBoxLayout(detailCard);
    detailLayout->setContentsMargins(14, 10, 12, 10);
    detailLayout->setSpacing(6);
    detailLayout->addWidget(m_modeRow);
    detailLayout->addWidget(m_fecRow);
    detailLayout->addWidget(m_queueRow);
    grid->addWidget(detailCard,    2, 0, 1, 2);
    rightSide->addLayout(grid);

    // ── Control Card ─────────────────────────────────────────────────────────
    m_ctrlLabel = new QLabel();
    m_ctrlLabel->setStyleSheet(Styles::section(15));
    rightSide->addWidget(m_ctrlLabel);

    auto ctrlCard   = new QFrame();
    ctrlCard->setObjectName("Card");
    auto ctrlLayout = new QVBoxLayout(ctrlCard);
    ctrlLayout->setSpacing(9);
    ctrlLayout->setContentsMargins(14, 13, 14, 13);

    // COM port row
    auto cfgRow = new QHBoxLayout();
    m_portCombo = new QComboBox();
    m_portCombo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    m_portCombo->setMinimumContentsLength(12);
    m_refreshBtn = new QPushButton("⟳");
    m_refreshBtn->setObjectName("Ghost");
    m_refreshBtn->setFixedSize(38, 34);
    m_refreshBtn->setStyleSheet("padding: 0; font-size: 16px;");
    connect(m_refreshBtn, &QPushButton::clicked, this, &MainWindow::refreshPorts);
    cfgRow->addWidget(m_portCombo, 1);
    cfgRow->addWidget(m_refreshBtn);
    ctrlLayout->addLayout(cfgRow);

    m_startBtn = new QPushButton();
    m_startBtn->setFixedHeight(42);
    connect(m_startBtn, &QPushButton::clicked, this, &MainWindow::toggleMission);
    ctrlLayout->addWidget(m_startBtn);

    m_aiLabel = new QLabel();
    m_aiLabel->setStyleSheet(Styles::section(12));
    ctrlLayout->addWidget(m_aiLabel);

    m_srBtn = new QPushButton();
    m_srBtn->setFixedHeight(38);
    connect(m_srBtn, &QPushButton::clicked, this, &MainWindow::toggleSR);
    ctrlLayout->addWidget(m_srBtn);

    m_rifeBtn = new QPushButton();
    m_rifeBtn->setFixedHeight(38);
    connect(m_rifeBtn, &QPushButton::clicked, this, &MainWindow::toggleRIFE);
    ctrlLayout->addWidget(m_rifeBtn);

    m_dualBtn = new QPushButton();
    m_dualBtn->setFixedHeight(38);
    connect(m_dualBtn, &QPushButton::clicked, this, &MainWindow::toggleDual);
    ctrlLayout->addWidget(m_dualBtn);

    // YOLO alert box
    m_yoloBox = new QFrame();
    auto yoloLayout = new QHBoxLayout(m_yoloBox);
    yoloLayout->setContentsMargins(12, 9, 12, 9);
    m_yoloTitle = new QLabel();
    m_yoloVal   = new QLabel();
    yoloLayout->addWidget(m_yoloTitle);
    yoloLayout->addWidget(m_yoloVal);
    yoloLayout->addStretch();
    ctrlLayout->addWidget(m_yoloBox);

    rightSide->addWidget(ctrlCard);
    rightSide->addStretch();

    content->addWidget(rightPanel);
    mainLayout->addLayout(content, 1);
}

void MainWindow::setupStyles() {
    setStyleSheet(Styles::MAIN_QSS);
    setWindowTitle("TIMWAVE Receiver — FINALE");
    resize(1280, 720);
}

// ── Port list ────────────────────────────────────────────────────────────────
void MainWindow::refreshPorts() {
    const QString previous = m_portCombo->currentData().toString();
    m_portCombo->clear();

    int preferred = -1;
    const auto ports = QSerialPortInfo::availablePorts();
    for (const auto &p : ports) {
        QString text = p.portName();
        if (!p.description().isEmpty())
            text += "  " + p.description();
        if (preferred < 0 && p.hasVendorIdentifier() && p.vendorIdentifier() == Config::VID_SILABS)
            preferred = m_portCombo->count(); // RX 板
        m_portCombo->addItem(text, p.portName());
        m_portCombo->setItemData(m_portCombo->count() - 1, text, Qt::ToolTipRole);
    }
    m_portCombo->addItem("SIM  UDP 5500 (sim_tx.py)", Config::SIM_LINK);

    const int keep = previous.isEmpty() ? -1 : m_portCombo->findData(previous);
    m_portCombo->setCurrentIndex(keep >= 0 ? keep : qMax(0, preferred));
}

// ── Start / Stop ─────────────────────────────────────────────────────────────
void MainWindow::toggleMission() {
    if (m_bridge)
        stopMission();
    else
        startMission();
}

void MainWindow::startMission() {
    m_activePort = m_portCombo->currentData().toString();
    if (m_activePort.isEmpty())
        return;

    m_failure.clear();
    m_log.clear();
    m_status = QJsonObject();
    m_buffer.clear();
    m_frame = QPixmap();

    const QString python = findPython();
    const QString script = findBridge();
    const QSize view = viewPixels();

    m_bridge = new QProcess(this);
    auto env = QProcessEnvironment::systemEnvironment();
    env.insert("PYTHONUTF8", "1"); // 中文訊息不受 cp950 影響
    m_bridge->setProcessEnvironment(env);

    connect(m_bridge, &QProcess::readyReadStandardOutput, this, &MainWindow::processOutput);
    connect(m_bridge, &QProcess::readyReadStandardError, this, &MainWindow::processLog);
    connect(m_bridge, &QProcess::errorOccurred, this, [this, python](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart)
            bridgeDied(tr2("Cannot start Python: ", "無法啟動 Python：") + python);
    });
    connect(m_bridge, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this]() {
                processOutput(); // 讀完最後的錯誤回報
                processLog();
                QString why = m_status.value("fatal").toString();
                if (why.isEmpty())
                    why = m_log.mid(qMax(0, int(m_log.size()) - 6)).join('\n');
                bridgeDied(why);
            });

    m_bridge->start(python, {script, m_activePort,
                             "--view", QString("%1x%2").arg(view.width()).arg(view.height()),
                             "--sr", m_srEnabled ? "1" : "0",
                             "--rife", m_rifeEnabled ? "1" : "0",
                             "--dual", m_dualView ? "1" : "0"});
    updateUI();
}

void MainWindow::stopMission() {
    if (m_bridge) {
        QProcess *p = m_bridge;
        m_bridge = nullptr;
        p->disconnect(this);
        if (p->state() != QProcess::NotRunning) {
            p->write("QUIT\n");
            if (!p->waitForFinished(800)) { // AI 載入途中還不會讀指令，直接結束
                p->kill();
                p->waitForFinished(1000);
            }
        }
        p->deleteLater();
    }
    m_buffer.clear();
    m_status = QJsonObject();
    m_frame = QPixmap();
    updateUI();
}

void MainWindow::bridgeDied(const QString &reason) {
    if (!m_bridge)
        return;
    stopMission();
    m_failure = reason.isEmpty() ? tr2("Receiver process stopped.", "接收程式已停止。") : reason;
    updateUI();
}

void MainWindow::sendCommand(const QByteArray &cmd) {
    if (m_bridge && m_bridge->state() == QProcess::Running)
        m_bridge->write(cmd + '\n');
}

// ── AI toggles ───────────────────────────────────────────────────────────────
void MainWindow::toggleSR() {
    m_srEnabled = !m_srEnabled;
    sendCommand(m_srEnabled ? "SR_ON" : "SR_OFF");
    updateAiButtons();
}

void MainWindow::toggleRIFE() {
    m_rifeEnabled = !m_rifeEnabled;
    sendCommand(m_rifeEnabled ? "RIFE_ON" : "RIFE_OFF");
    updateAiButtons();
}

// 左＝RX 原始畫面，右＝兩個模型都開。關掉後回到原本的 SR / RIFE 設定。
void MainWindow::toggleDual() {
    m_dualView = !m_dualView;
    sendCommand(m_dualView ? "DUAL_ON" : "DUAL_OFF");
    m_dualHeader->setVisible(m_dualView);
    updateUI();
}

void MainWindow::toggleLanguage() {
    m_isEnglish = !m_isEnglish;
    updateUI();
}

// ── Video ────────────────────────────────────────────────────────────────────
QSize MainWindow::viewPixels() const {
    const QSizeF s = QSizeF(m_videoLabel->size()) * m_videoLabel->devicePixelRatioF();
    return s.toSize().expandedTo(QSize(320, 180));
}

void MainWindow::sendViewSize() {
    const QSize v = viewPixels();
    sendCommand("VIEW " + QByteArray::number(v.width()) + ' ' + QByteArray::number(v.height()));
}

bool MainWindow::eventFilter(QObject *obj, QEvent *event) {
    if (obj == m_videoLabel && event->type() == QEvent::Resize) {
        sendViewSize();
        showFrame();
    }
    return QMainWindow::eventFilter(obj, event);
}

void MainWindow::showFrame() {
    if (m_frame.isNull())
        return;
    // bridge 已經先縮到影像區大小；只有視窗剛改變大小或放得比 1080p 大時才需要再縮放
    const QSize target = m_frame.size().scaled(viewPixels(), Qt::KeepAspectRatio);
    QPixmap pm = m_frame;
    if (qAbs(pm.width() - target.width()) > 2)
        pm = pm.scaled(target, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    pm.setDevicePixelRatio(m_videoLabel->devicePixelRatioF());
    m_videoLabel->setPixmap(pm);
}

// ── Bridge output ────────────────────────────────────────────────────────────
//  b'FNLX' | type (1B) | length (4B, little-endian) | payload
//  type 1 = JPEG，type 2 = JSON 狀態
void MainWindow::processOutput() {
    constexpr int HDR = 9;
    if (!m_bridge)
        return;
    m_buffer.append(m_bridge->readAllStandardOutput());

    QByteArray jpeg;
    bool gotStatus = false;
    qsizetype pos = 0;
    while (m_buffer.size() - pos >= HDR) {
        const char *p = m_buffer.constData() + pos;
        const quint32 len = qFromLittleEndian<quint32>(p + 5);
        if (memcmp(p, "FNLX", 4) != 0 || len > 20'000'000) {
            const qsizetype next = m_buffer.indexOf("FNLX", pos + 1);
            pos = next < 0 ? m_buffer.size() - 3 : next;
            continue;
        }
        if (m_buffer.size() - pos < HDR + qsizetype(len))
            break;
        if (p[4] == 1) {
            jpeg = m_buffer.mid(pos + HDR, len); // 一次來好幾張時只畫最新的
        } else if (p[4] == 2) {
            m_status = QJsonDocument::fromJson(m_buffer.mid(pos + HDR, len)).object();
            gotStatus = true;
        }
        pos += HDR + len;
    }
    m_buffer.remove(0, pos);

    if (!jpeg.isEmpty()) {
        QImage img;
        if (img.loadFromData(jpeg, "JPG")) {
            m_frame = QPixmap::fromImage(std::move(img));
            showFrame();
        }
    }
    if (gotStatus) {
        updateTelemetry();
        updateAiButtons();
    }
}

void MainWindow::processLog() {
    if (!m_bridge)
        return;
    const QString text = QString::fromUtf8(m_bridge->readAllStandardError());
    for (const QString &line : text.split('\n', Qt::SkipEmptyParts)) {
        qDebug().noquote() << "[bridge]" << line.trimmed();
        m_log << line.trimmed();
    }
    while (m_log.size() > 200)
        m_log.removeFirst();
}

// ============================================================================
//  畫面更新
// ============================================================================
void MainWindow::setPill(const QString &text, const QString &color) {
    m_statusLabel->setText(text);
    m_statusLabel->setStyleSheet(
        QString("color: %1; font-weight: 700; font-size: 13px;"
                "background: %2; padding: 9px 16px; border-radius: 8px;"
                "border: 1px solid %3;")
            .arg(color, Styles::CARD_BG, color == Styles::TEXT_MAIN ? Styles::BORDER : color));
}

void MainWindow::updateUI() {
    m_logoMain->setText(tr2("Long-Range UAV", "遠距離無人機"));
    m_logoSub->setText(tr2("Image Transmission Simulation System", "無線影像傳輸模擬系統"));
    m_feedLabel->setText(tr2("▶  PRIMARY FEED", "▶  主畫面"));
    m_telLabel->setText(tr2("TELEMETRY", "遙測數據"));
    m_ctrlLabel->setText(tr2("CONTROL", "控制面板"));
    m_aiLabel->setText(tr2("AI MODELS", "AI 模型"));

    m_fpsCard->titleLbl->setText(tr2("OUTPUT FPS", "輸出幀率"));
    m_rssiCard->titleLbl->setText(tr2("LINK RSSI", "訊號強度"));
    m_successCard->titleLbl->setText(tr2("FRAMES OK", "正確幀數"));
    m_rateCard->titleLbl->setText(tr2("PACKET SUCCESS", "封包成功率"));
    m_modeRow->titleLbl->setText(tr2("TX MODE", "發送模式"));
    m_fecRow->titleLbl->setText(tr2("FEC", "FEC 糾錯"));
    m_queueRow->titleLbl->setText(tr2("DISPLAY", "顯示佇列"));

    m_rateCard->setToolTip(tr2("Valid packets received ÷ 113 packets/s sent by TX (last 1.5 s)",
                               "收到的有效封包 ÷ TX 每秒 113 個封包（最近 1.5 秒）"));
    m_fecRow->setToolTip(tr2("Counted in GOP blocks (3 frames each)\n"
                             "Rescued: missing data packets rebuilt by FEC\n"
                             "Lost: too many missing packets",
                             "以 GOP 區塊計算（一個區塊 3 張畫面）\n救回：有掉包、但靠 FEC 還原\n遺失：掉太多、還原不了"));
    m_refreshBtn->setToolTip(tr2("Rescan COM ports", "重新掃描 COM 埠"));
    m_yoloTitle->setText(tr2("YOLO ALERT:", "YOLO 警示："));

    const bool running = m_bridge != nullptr;
    m_portCombo->setEnabled(!running);
    m_refreshBtn->setEnabled(!running);
    m_startBtn->setText(running ? tr2("■  TERMINATE LINK", "■  中斷連線")
                                : tr2("▶  START LINK", "▶  開始連線"));
    setRole(m_startBtn, running ? "StopBtn" : "StartBtn");

    updateTelemetry();
    updateAiButtons();
}

void MainWindow::updateTelemetry() {
    const QJsonObject &s = m_status;
    const QString state  = s.value("state").toString();
    const bool running   = m_bridge != nullptr;
    const bool live      = running && s.contains("state");
    const bool receiving = live && state == "receiving";
    const QString port   = m_activePort.startsWith("udp:") ? QString("SIM") : m_activePort;

    // ── 連線狀態 + 還沒有畫面時的說明 ────────────────────────────────────────
    QString hint;
    if (!running && !m_failure.isEmpty()) {
        setPill(tr2("✖  RECEIVER STOPPED", "✖  接收程式錯誤"), Styles::DANGER);
        hint = m_failure;
    } else if (!running) {
        setPill(tr2("STANDING BY...", "待命中..."), Styles::TEXT_MAIN);
    } else if (!live || state == "opening") {
        setPill(tr2("OPENING: ", "開啟中：") + port, Styles::AMBER);
    } else if (receiving) {
        setPill(tr2("⬤  LINK ACTIVE: ", "⬤  連線中：") + port, Styles::SUCCESS);
        hint = tr2("Receiving packets, waiting for the first complete GOP...",
                   "已收到封包，等待第一個完整的 GOP…");
    } else if (state == "waiting") {
        setPill(tr2("WAITING FOR TX: ", "等待 TX 訊號：") + port, Styles::AMBER);
        hint = tr2("Port is open, but no valid packet has arrived yet.",
                   "埠已開啟，但還沒收到任何有效封包。");
    } else if (state == "lost") {
        setPill(tr2("SIGNAL LOST: ", "訊號中斷：") + port, Styles::AMBER);
    } else {
        setPill(tr2("✖  PORT ERROR: ", "✖  埠錯誤：") + port, Styles::DANGER);
        if (state == "busy")
            hint = tr2("%1 is in use by another program. Retrying...",
                       "%1 被其他程式占用，持續重試中…").arg(port);
        else if (state == "missing")
            hint = tr2("%1 not found. Check the USB cable. Retrying...",
                       "找不到 %1，請檢查 USB 線，持續重試中…").arg(port);
        else
            hint = s.value("error").toString();
    }
    if (m_frame.isNull()) {
        if (hint.isEmpty())
            m_videoLabel->clear(); // setText("") 不會清掉舊畫面
        else
            m_videoLabel->setText(hint);
    }

    // ── 遙測 ─────────────────────────────────────────────────────────────────
    const auto num = [&s](const char *k) { return s.value(QLatin1String(k)).toDouble(); };
    const auto cnt = [&s](const char *k) { return QString::number(s.value(QLatin1String(k)).toInteger()); };
    const bool hasMode = live && s.value("has_mode").toBool();

    m_fpsCard->set(live ? QString::number(num("out_fps"), 'f', 1) : "-",
                   live ? QString("FPS (RX %1)").arg(num("rx_fps"), 0, 'f', 1) : "FPS");
    m_rssiCard->set(receiving && !s.value("rssi").isNull() ? cnt("rssi") : "-", "dBm");
    const bool undecoded = live && s.value("undecoded").toInteger() > 0;
    m_successCard->set(live ? cnt("frames") : "-",
                       undecoded ? tr2("FRM (%1 bad)", "張（%1 解不出）").arg(cnt("undecoded"))
                                 : tr2("FRM", "張"));
    m_rateCard->set(live ? QString::number(num("psr"), 'f', 1) : "-", "%");

    if (hasMode) {
        const QString key = s.value("mode").toString();
        const QString name = key == "quality"     ? tr2("QUALITY", "高畫質")
                           : key == "performance" ? tr2("PERFORMANCE", "高流暢")
                                                  : tr2("BALANCED", "平衡");
        m_modeRow->set(name, QString("CRF %1  ·  TX %2 fps")
                                  .arg(cnt("crf"))
                                  .arg(num("mode_tx_fps"), 0, 'g', 3));
    } else {
        m_modeRow->set("-", "");
    }

    if (live) {
        QString extra = tr2("OK %1", "完成 %1").arg(cnt("blocks_ok"));
        if (s.value("auth_fail").toInteger() > 0)
            extra += tr2("  ·  Auth fail %1", "  ·  解密失敗 %1").arg(cnt("auth_fail"));
        m_fecRow->set(tr2("Rescued %1  Lost %2", "救回 %1  遺失 %2")
                           .arg(cnt("fec_saved"), cnt("blocks_lost")), extra);
        m_queueRow->set(QString("RIFE %1  SR %2")
                             .arg(s.value("rife_on").toBool() ? "✓" : "✗",
                                  s.value("sr_on").toBool() ? "✓" : "✗"),
                         "Q: " + cnt("queue"));
    } else {
        m_fecRow->set("-", "");
        m_queueRow->set("-", "");
    }

    // ── 雙畫面標題 ───────────────────────────────────────────────────────────
    const bool aiReady = live && s.value("sr_ok").toBool() && s.value("rife_ok").toBool();
    const QString aiState = s.value("ai").toString();
    QString raw = tr2("RAW  (no AI)", "原始畫面（未經 AI）");
    QString opt = tr2("AI ENHANCED  (RealESRGAN + RIFE)", "AI 優化（RealESRGAN + RIFE）");
    if (live && !aiReady)
        opt = aiState == "loading" ? tr2("AI MODELS LOADING...", "AI 模型載入中…")
                                   : tr2("⚠ AI NOT LOADED — same as raw", "⚠ AI 未載入，目前與左邊相同");
    else if (receiving) {
        raw += QString("  ·  %1 fps").arg(num("rx_fps"), 0, 'f', 1);
        opt += QString("  ·  %1 fps").arg(num("out_fps"), 0, 'f', 1);
    }
    const QString side = "color: %1; font-size: 13px; font-weight: 700;";
    m_rawLabel->setText(raw);
    m_rawLabel->setStyleSheet(side.arg(Styles::TEXT_MAIN));
    m_aiSideLabel->setText(opt);
    m_aiSideLabel->setStyleSheet(side.arg(live && !aiReady ? Styles::AMBER : Styles::CYAN));

    // ── YOLO 警示 ────────────────────────────────────────────────────────────
    const bool alert = receiving && s.value("yolo").toBool();
    m_yoloVal->setText(alert       ? tr2("⚠ PERSON DETECTED", "⚠ 偵測到人員")
                       : receiving ? tr2("NO ALERT", "無警示")
                                   : tr2("WAITING...", "等待中..."));
    m_yoloBox->setStyleSheet(
        QString("QFrame { background: %1; border: 1px solid %2; border-radius: 8px; }"
                "QLabel { border: none; background: transparent; }")
            .arg(alert ? "#5A1A1A" : Styles::BG_DARK, alert ? Styles::DANGER : Styles::BORDER));
    m_yoloTitle->setStyleSheet(QString("color: %1; font-size: 11px; font-weight: 700;")
                                   .arg(alert ? "#FFFFFF" : Styles::TEXT_DIM));
    m_yoloVal->setStyleSheet(QString("color: %1; font-size: 12px; font-weight: 700;")
                                 .arg(alert ? "#FFFFFF" : receiving ? Styles::SUCCESS : Styles::AMBER));
}

void MainWindow::updateAiButtons() {
    const QString ai   = m_status.value("ai").toString();
    const bool running = m_bridge != nullptr;
    const bool loading = running && (ai.isEmpty() || ai == "loading");

    const auto apply = [&](QPushButton *btn, const QString &name, bool enabled, const char *okKey,
                           const char *msKey, const QString &onRole, const QString &tip) {
        const bool missing = running && !loading && !m_status.value(QLatin1String(okKey)).toBool();
        QString tag = m_dualView ? tr2("[ LOCKED ]", "[ 鎖定啟用 ]")
                      : enabled  ? tr2("[ ON ]", "[ 啟用 ]")
                                 : tr2("[ OFF ]", "[ 停用 ]");
        if (loading && enabled)
            tag = tr2("[ LOADING ]", "[ 載入中 ]");
        else if (missing)
            tag = tr2("[ N/A ]", "[ 未載入 ]");
        btn->setText(name + "  " + tag);
        btn->setEnabled(!m_dualView);
        setRole(btn, enabled && !missing && !loading ? onRole : QString("ToggleOff"));

        QString t = tip;
        if (missing)
            t = tr2("Not loaded: ", "未載入：") + m_status.value("ai_msg").toString();
        else if (running && !loading && enabled)
            t += QString("\n%1 ms / keyframe").arg(m_status.value(QLatin1String(msKey)).toDouble(), 0, 'f', 1);
        btn->setToolTip(t);
    };
    const bool sr   = m_srEnabled || m_dualView;
    const bool rife = m_rifeEnabled || m_dualView;
    apply(m_srBtn, "◆  REALESRGAN", sr, "sr_ok", "sr_ms", "ToggleSR",
          tr2("RealESRGAN super-resolution, 480×270 → 1920×1080", "RealESRGAN 超解析度，480×270 → 1920×1080"));
    apply(m_rifeBtn, tr2("◈  RIFE INTERPOLATION", "◈  RIFE 補幀"), rife, "rife_ok", "rife_ms",
          "ToggleRIFE", tr2("RIFE frame interpolation ×6", "RIFE 補幀 6 倍"));

    m_dualBtn->setText(tr2("◧  DUAL VIEW", "◧  雙畫面比較") + "  " +
                       (m_dualView ? tr2("[ ON ]", "[ 啟用 ]") : tr2("[ OFF ]", "[ 停用 ]")));
    setRole(m_dualBtn, m_dualView ? "ToggleDual" : "ToggleOff");
    m_dualBtn->setEnabled(!loading); // AI 載入期間 bridge 還不會讀指令，等載入完再讓人切換
    m_dualBtn->setToolTip(tr2("Left: raw received picture. Right: both AI models on.\n"
                              "Both sides show the same moment.",
                              "左：RX 收到的原始畫面　右：兩個 AI 模型都開\n兩邊顯示的是同一時刻"));
}
