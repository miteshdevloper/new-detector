import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window

ApplicationWindow {
    id: app
    property var backendRef
    visible: true
    width: 1440
    height: 900
    minimumWidth: 1100
    minimumHeight: 700
    title: "New Detector"
    color: "#070b14"

    property string page: "Overview"
    property color cyan: "#38bdf8"
    property color panel: "#101a2a"
    property color line: "#20324b"
    property color muted: "#8192aa"

    RowLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: 235
            color: "#09111e"
            border.color: line
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 18
                spacing: 8
                RowLayout {
                    Layout.bottomMargin: 24
                    Rectangle { width: 34; height: 34; radius: 11; color: cyan
                        Text { anchors.centerIn: parent; text: "N"; color: "#06101e"; font.bold: true; font.pixelSize: 19 }
                    }
                    Column { Text { text: "NEW DETECTOR"; color: "white"; font.bold: true }
                        Text { text: "ATTENDANCE OS"; color: muted; font.pixelSize: 10 } }
                }
                Repeater {
                    model: ["Overview", "Live Camera", "Attendance", "Employees", "Cameras & Zones", "Settings"]
                    delegate: Button {
                        Layout.fillWidth: true
                        text: modelData
                        highlighted: page === modelData
                        contentItem: Text { text: parent.text; color: parent.highlighted ? "white" : muted; verticalAlignment: Text.AlignVCenter }
                        background: Rectangle { radius: 9; color: parent.highlighted ? "#172942" : "transparent"; border.color: parent.highlighted ? cyan : "transparent" }
                        onClicked: page = modelData
                    }
                }
                Item { Layout.fillHeight: true }
                Text { text: "â—  LOCAL SYSTEM ONLINE"; color: "#22c55e"; font.pixelSize: 11 }
                Text { text: "CUDA acceleration active"; color: muted; font.pixelSize: 11 }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0
            Rectangle {
                Layout.fillWidth: true; height: 70; color: "#09111e"; border.color: line
                RowLayout { anchors.fill: parent; anchors.leftMargin: 28; anchors.rightMargin: 28
                    Text { text: "COMMAND CENTER  /  " + page.toUpperCase(); color: muted; font.pixelSize: 13 }
                    Item { Layout.fillWidth: true }
                    Text { text: "GPU CUDA"; color: "#9af7bb"; font.bold: true }
                    Rectangle { width: 34; height: 34; radius: 17; color: "#315574"; Text { anchors.centerIn: parent; text: "M"; color: "white"; font.bold: true } }
                }
            }
            StackLayout {
                Layout.fillWidth: true; Layout.fillHeight: true
                currentIndex: ["Overview","Live Camera","Attendance","Employees","Cameras & Zones","Settings"].indexOf(page)
                Item { Overview { backendRef: app.backendRef } }
                Item { CameraView { backendRef: app.backendRef } }
                Item { AttendanceView { backendRef: app.backendRef } }
                Item { EmployeesView { backendRef: app.backendRef } }
                Item { CamerasView { backendRef: app.backendRef } }
                Item { SettingsView { backendRef: app.backendRef } }
            }
        }
    }

    component Surface: Rectangle {
        color: panel; radius: 14; border.color: line
    }
    component SectionTitle: Text {
        color: "white"; font.pixelSize: 16; font.bold: true
    }
    component Overview: Item {
        property var backendRef
        ColumnLayout { anchors.fill: parent; anchors.margins: 28; spacing: 18
            Text { text: "Attendance overview"; color: "white"; font.pixelSize: 28; font.bold: true }
            Text { text: "Local attendance intelligence for your institute."; color: muted }
            RowLayout { Layout.fillWidth: true; spacing: 14
                Repeater { model: [["PEOPLE PRESENT", backendRef.activeCount], ["ATTENDANCE EVENTS", backendRef.events.length], ["REGISTERED", backendRef.employeeCount], ["ENGINE", "GPU CUDA"]]
                    delegate: Surface { Layout.fillWidth: true; Layout.preferredHeight: 105
                        Column { anchors.margins: 16; anchors.fill: parent; spacing: 10
                            Text { text: modelData[0]; color: muted; font.pixelSize: 11 }
                            Text { text: modelData[1]; color: "white"; font.pixelSize: 28; font.bold: true }
                        }
                    }
                }
            }
            RowLayout { Layout.fillWidth: true; Layout.fillHeight: true; spacing: 16
                Surface { Layout.fillWidth: true; Layout.fillHeight: true
                    ColumnLayout { anchors.fill: parent; anchors.margins: 16
                        RowLayout { Layout.fillWidth: true
                            Text { text: "LIVE CAMERA"; color: "white"; font.bold: true }
                            Item { Layout.fillWidth: true }
                            Text { text: backendRef.running ? "LIVE" : "OFFLINE"; color: backendRef.running ? "#22c55e" : "#ef4444" }
                        }
                        Image { Layout.fillWidth: true; Layout.fillHeight: true; source: "image://camera/live"; fillMode: Image.PreserveAspectFit; cache: false }
                        RowLayout {
                            ComboBox { model: backendRef.cameraOptions; currentIndex: backendRef.cameraIndex; onActivated: backendRef.setCamera(currentText); implicitWidth: 130 }
                            Button { text: backendRef.running ? "Stop camera" : "Start camera"; onClicked: backendRef.running ? backendRef.stopCamera() : backendRef.startCamera() }
                            Button { text: backendRef.bodyOverlay ? "Body overlay ON" : "Body overlay OFF"; onClicked: backendRef.toggleBody() }
                            Button { text: "Start recognition"; onClicked: backendRef.startRecognition() }
                        }
                    }
                }
                Surface { Layout.preferredWidth: 360; Layout.fillHeight: true
                    ColumnLayout { anchors.fill: parent; anchors.margins: 16
                        SectionTitle { text: "REGISTERED EMPLOYEES" }
                        ListView { Layout.fillWidth: true; Layout.fillHeight: true; model: backendRef.employees; clip: true; delegate: Rectangle { width: ListView.view.width; height: 58; color: "#0c1727"; radius: 9; anchors.margins: 3
                                RowLayout { anchors.fill: parent; anchors.margins: 10
                                    Text { text: (model.name || "?").slice(0,1).toUpperCase(); color: cyan; font.bold: true; Layout.preferredWidth: 28 }
                                    Column { Layout.fillWidth: true
                                        Text { text: model.name; color: "white"; font.bold: true }
                                        Text { text: (model.role || "Employee") + " Â· " + (model.department || "â€”"); color: muted; font.pixelSize: 11 }
                                    }
                                    Text { text: "READY"; color: "#9af7bb"; font.pixelSize: 10 }
                                }
                            } }
                    }
                }
            }
        }
    }
    component CameraView: Item {
        property var backendRef
        Image { anchors.fill: parent; anchors.margins: 28; source: "image://camera/live"; fillMode: Image.PreserveAspectFit; cache: false }
    }
    component AttendanceView: Item {
        property var backendRef
        ColumnLayout { anchors.fill: parent; anchors.margins: 28
            Text { text: "Attendance log"; color: "white"; font.pixelSize: 28; font.bold: true }
            ListView { Layout.fillWidth: true; Layout.fillHeight: true; model: backendRef.events
                delegate: Surface { width: ListView.view.width; height: 65
                    RowLayout { anchors.fill: parent; anchors.margins: 14
                        Text { text: model.name; color: "white"; Layout.preferredWidth: 170 }
                        Text { text: model.zone || "â€”"; color: cyan; Layout.preferredWidth: 130 }
                        Text { text: String(model.enter_ts || "").slice(11,19); color: muted }
                        Item { Layout.fillWidth: true }
                        Text { text: model.exit_ts ? "CLOSED" : "ACTIVE"; color: model.exit_ts ? muted : "#22c55e" }
                    }
                }
            }
        }
    }
    component EmployeesView: Item {
        property var backendRef
        ColumnLayout { anchors.fill: parent; anchors.margins: 28
            Text { text: "Registered employees"; color: "white"; font.pixelSize: 28; font.bold: true }
            GridView { Layout.fillWidth: true; Layout.fillHeight: true; cellWidth: 280; cellHeight: 150; model: backendRef.employees
                delegate: Surface { width: 260; height: 125
                    Column { anchors.margins: 16; anchors.fill: parent; spacing: 8
                        Text { text: model.name; color: "white"; font.pixelSize: 17; font.bold: true }
                        Text { text: model.department || "No department"; color: muted }
                        Text { text: "Employee ID  " + model.id; color: cyan; font.pixelSize: 11 }
                    }
                }
            }
        }
    }
    component CamerasView: Item {
        property var backendRef
        Column { anchors.margins: 28; anchors.fill: parent; spacing: 18
            Text { text: "Cameras & zones"; color: "white"; font.pixelSize: 28; font.bold: true }
            Surface { width: 420; height: 130
                Column { anchors.margins: 18; anchors.fill: parent; spacing: 9
                    Text { text: "Entrance camera"; color: "white"; font.bold: true }
                    Text { text: "USB webcam Â· entrance zone"; color: muted }
                    Text { text: backendRef.running ? "ONLINE" : "OFFLINE"; color: backendRef.running ? "#22c55e" : "#ef4444" }
                }
            }
        }
    }
    component SettingsView: Item {
        property var backendRef
        Column { anchors.margins: 28; anchors.fill: parent; spacing: 18
            Text { text: "Settings"; color: "white"; font.pixelSize: 28; font.bold: true }
            Surface { width: 500; height: 150
                Column { anchors.margins: 18; anchors.fill: parent; spacing: 16
                    Text { text: "Detection display"; color: "white"; font.bold: true }
                    Row { spacing: 14
                        Text { text: "Body overlay"; color: muted }
                        Button { text: backendRef.bodyOverlay ? "ON" : "OFF"; onClicked: backendRef.toggleBody() }
                    }
                }
            }
        }
    }
}



