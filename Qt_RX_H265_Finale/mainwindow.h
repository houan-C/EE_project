#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QComboBox>
#include <QFrame>
#include <QJsonObject>
#include <QLabel>
#include <QMainWindow>
#include <QPixmap>
#include <QProcess>
#include <QPushButton>
#include <QStringList>

class InfoCard;
class InfoRow;

class MainWindow : public QMainWindow {
  Q_OBJECT

public:
  MainWindow(QWidget *parent = nullptr);
  ~MainWindow();

protected:
  bool eventFilter(QObject *obj, QEvent *event) override;

private slots:
  void toggleMission();
  void processOutput();
  void processLog();
  void refreshPorts();
  void toggleSR();
  void toggleRIFE();
  void toggleDual();
  void toggleLanguage();

private:
  void setupUi();
  void setupStyles();
  void startMission();
  void stopMission();
  void bridgeDied(const QString &reason);
  void sendCommand(const QByteArray &cmd);
  void sendViewSize();
  void showFrame();

  // 所有文字與顏色都由「目前狀態 + 語言」重畫，切換語言時不會漏掉
  void updateUI();
  void updateTelemetry();
  void updateAiButtons();
  void setPill(const QString &text, const QString &color);
  QString tr2(const char *en, const char *zh) const;

  QSize viewPixels() const;

  QProcess *m_bridge = nullptr;
  QByteArray m_buffer;
  QJsonObject m_status;     // bridge 最近一次回報的狀態
  QStringList m_log;        // bridge 的文字輸出，出錯時拿來顯示
  QString m_failure;        // 非空字串 = bridge 啟動失敗或中途結束
  QString m_activePort;
  QPixmap m_frame;

  QLabel *m_videoLabel;
  QWidget *m_dualHeader;
  QLabel *m_rawLabel;
  QLabel *m_aiSideLabel;
  QComboBox *m_portCombo;
  QPushButton *m_refreshBtn;
  QPushButton *m_startBtn;
  QPushButton *m_srBtn;
  QPushButton *m_rifeBtn;
  QPushButton *m_dualBtn;
  QPushButton *m_langBtn;
  QLabel *m_statusLabel;

  QLabel *m_logoMain;
  QLabel *m_logoSub;
  QLabel *m_feedLabel;
  QLabel *m_telLabel;
  QLabel *m_ctrlLabel;
  QLabel *m_aiLabel;
  QFrame *m_yoloBox;
  QLabel *m_yoloTitle;
  QLabel *m_yoloVal;

  InfoCard *m_fpsCard;
  InfoCard *m_rssiCard;
  InfoCard *m_successCard;
  InfoCard *m_rateCard;
  InfoRow *m_modeRow;
  InfoRow *m_fecRow;
  InfoRow *m_queueRow;

  bool m_isEnglish   = true;
  bool m_srEnabled   = true;
  bool m_rifeEnabled = true;
  bool m_dualView    = false;
};
#endif // MAINWINDOW_H
