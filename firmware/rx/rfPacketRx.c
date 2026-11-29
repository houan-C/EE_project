/*
 *  ======== rfPacketRx.c ========
 *  CC1354P10-6 915MHz RSSI & Packet Sniffer
 */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <ti/drivers/GPIO.h>
#include <ti/drivers/UART2.h>
#include <ti/drivers/rf/RF.h>

#include <ti/devices/DeviceFamily.h>
#include DeviceFamily_constructPath(driverlib/rf_mailbox.h)
#include DeviceFamily_constructPath(driverlib/rf_common_cmd.h)
#include DeviceFamily_constructPath(driverlib/rf_prop_cmd.h)
#include DeviceFamily_constructPath(driverlib/rf_prop_mailbox.h)
#include "RFQueue.h"

#include "ti_drivers_config.h"
#include "ti_radio_config.h"

#define MAX_PKT_LENGTH        128
#define NUM_DATA_ENTRIES      2
#define NUM_APPENDED_BYTES    2
#define RX_BUF_SIZE           (((MAX_PKT_LENGTH + RF_QUEUE_DATA_ENTRY_HEADER_SIZE + NUM_APPENDED_BYTES) + 3) & ~3)

static RF_Object rfObject;
static RF_Handle rfHandle;
static UART2_Handle uart;

static uint8_t rxDataEntryBuffer[NUM_DATA_ENTRIES][RX_BUF_SIZE] __attribute__((aligned(4)));
static dataQueue_t dataQueue;
static rfc_dataEntryGeneral_t* currentDataEntry;

/* 封包接收回呼函式 */
static void rxCallback(RF_Handle h, RF_CmdHandle ch, RF_EventMask e)
{
    size_t bytesWritten;

    if (e & RF_EventRxEntryDone)
    {
        currentDataEntry = RFQueue_getDataEntry();
        uint8_t *pktData = &currentDataEntry->data;
        uint8_t pktLen = pktData[0];
        int8_t pktRssi = (int8_t)pktData[pktLen + 1];

        char logBuffer[96];
        snprintf(logBuffer, sizeof(logBuffer), 
                 "\r\n>>> [PACKET RECEIVED!] Pkt RSSI: %d dBm | Len: %d Bytes <<<\r\n", 
                 (int)pktRssi, (int)pktLen);
        UART2_write(uart, logBuffer, strlen(logBuffer), &bytesWritten);

        RFQueue_nextEntry();
    }
}

void *mainThread(void *arg0)
{
    RF_Params rfParams;
    UART2_Params uartParams;
    size_t bw;
    char logBuf[96];

    GPIO_init();

    /* 1. 初始化 UART2 */
    UART2_Params_init(&uartParams);
    uartParams.baudRate = 115200;
    uart = UART2_open(CONFIG_UART2_0, &uartParams);

    char bootMsg[] = "\r\n[RF SNIFFER] System Online! Setting Antenna Switch...\r\n";
    UART2_write(uart, bootMsg, strlen(bootMsg), &bw);

    /* 2. 手動強制將射頻天線開關鎖定至 Sub-1GHz (DIO35 = HIGH) */
    GPIO_setConfig(CONFIG_RF_SUB1GHZ, GPIO_CFG_OUT_STD | GPIO_CFG_OUT_HIGH);
    GPIO_write(CONFIG_RF_SUB1GHZ, 1);
    GPIO_setConfig(CONFIG_RF_24GHZ, GPIO_CFG_OUT_STD | GPIO_CFG_OUT_LOW);
    GPIO_write(CONFIG_RF_24GHZ, 0);
    GPIO_setConfig(CONFIG_RF_HIGH_PA, GPIO_CFG_OUT_STD | GPIO_CFG_OUT_LOW);
    GPIO_write(CONFIG_RF_HIGH_PA, 0);

    /* 3. 配置接收佇列 */
    RFQueue_defineQueue(&dataQueue,
                        (uint8_t*)rxDataEntryBuffer,
                        sizeof(rxDataEntryBuffer),
                        NUM_DATA_ENTRIES,
                        MAX_PKT_LENGTH);

    /* 4. 開啟射頻核心 (915MHz 50kbps) */
    RF_Params_init(&rfParams);
    rfHandle = RF_open(&rfObject, &RF_prop_2gfsk50kbps_0, 
                       (RF_RadioSetup*)&RF_cmdPropRadioDivSetup_2gfsk50kbps_0, &rfParams);

    if (!rfHandle)
    {
        char errMsg[] = "[ERR] RF_open Failed! Check Crystal Settings.\r\n";
        UART2_write(uart, errMsg, strlen(errMsg), &bw);
        while (1);
    }

    /* 5. 鎖定載波頻率 */
    RF_runCmd(rfHandle, (RF_Op*)&RF_cmdFs_2gfsk50kbps_0, RF_PriorityNormal, NULL, 0);

    /* 6. 配置並非同步啟動接收機 */
    RF_cmdPropRx_2gfsk50kbps_0.pQueue = &dataQueue;
    RF_cmdPropRx_2gfsk50kbps_0.rxConf.bAutoFlushIgnored = 1;
    RF_cmdPropRx_2gfsk50kbps_0.rxConf.bAutoFlushCrcErr = 1;
    RF_cmdPropRx_2gfsk50kbps_0.maxPktLen = MAX_PKT_LENGTH;
    RF_cmdPropRx_2gfsk50kbps_0.pktConf.bRepeatOk = 1;
    RF_cmdPropRx_2gfsk50kbps_0.pktConf.bRepeatNok = 1;

    RF_postCmd(rfHandle, (RF_Op*)&RF_cmdPropRx_2gfsk50kbps_0, RF_PriorityNormal, 
               &rxCallback, RF_EventRxEntryDone);

    char readyMsg[] = "[RF SNIFFER] Receiver Active on 915.0000 MHz! Monitoring RSSI...\r\n";
    UART2_write(uart, readyMsg, strlen(readyMsg), &bw);

    /* 7. 主迴圈：每 200ms 讀取即時空中底噪 RSSI */
    uint32_t count = 0;
    while (1)
    {
        int8_t currentRssi = RF_getRssi(rfHandle);
        uint16_t rxStatus  = RF_cmdPropRx_2gfsk50kbps_0.status;

        /* 正常接收狀態下 status 會是 0x0001 (ACTIVE) */
        snprintf(logBuf, sizeof(logBuf), 
                 "#%lu | Status: 0x%04X | Air RSSI: %4d dBm\r\n", 
                 (unsigned long)count++, rxStatus, (int)currentRssi);
        UART2_write(uart, logBuf, strlen(logBuf), &bw);

        usleep(200000); // 200ms
    }
}

/* 天線回呼占位符 */
const uint8_t you_must_implement_rfDriverCallbackAntennaSwitching_see_generated_ti_drivers_config_c_in_debug_folder_or_sysconfig_preview = 0;
void rfDriverCallbackAntennaSwitching(RF_Handle client, RF_GlobalEvent events, void *arg)
{
    (void)client;
    (void)arg;
}