cmake_minimum_required(VERSION 3.19)
project(RX_FINALE LANGUAGES CXX)

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Widgets SerialPort)

qt_standard_project_setup()

qt_add_executable(RX_FINALE
    WIN32 MACOSX_BUNDLE
    main.cpp
    mainwindow.cpp
    mainwindow.h
)

# 讓程式不管在哪個 build 資料夾執行，都找得到旁邊的 rx_bridge_finale.py
target_compile_definitions(RX_FINALE PRIVATE
    RX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(RX_FINALE
    PRIVATE
        Qt::Core
        Qt::Gui
        Qt::Widgets
        Qt::SerialPort
)

include(GNUInstallDirs)

install(TARGETS RX_FINALE
    BUNDLE  DESTINATION .
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

qt_generate_deploy_app_script(
    TARGET RX_FINALE
    OUTPUT_SCRIPT deploy_script
    NO_UNSUPPORTED_PLATFORM_ERROR
)
install(SCRIPT ${deploy_script})
