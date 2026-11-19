-- MySQL schema of the monitoring platform.
-- Five tables as designed in the thesis (chapter 4.2): account, device, digit, project, warning.
-- `digit` and `warning` are written by this repository; the other tables are managed by
-- the web dashboard.

CREATE DATABASE IF NOT EXISTS alarm DEFAULT CHARACTER SET utf8mb4;
USE alarm;

CREATE TABLE IF NOT EXISTS account (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    username      VARCHAR(64)  NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role          ENUM('admin', 'user') NOT NULL DEFAULT 'user',
    created_at    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS project (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    name        VARCHAR(128) NOT NULL,
    manager_id  INT,
    start_date  DATE,
    end_date    DATE,
    FOREIGN KEY (manager_id) REFERENCES account(id)
);

CREATE TABLE IF NOT EXISTS device (
    id           INT PRIMARY KEY,               -- matches device_id in `digit`
    name         VARCHAR(64)  NOT NULL,
    type         ENUM('thermo_hygrometer', 'camera') NOT NULL,
    mac_address  VARCHAR(32),
    position     VARCHAR(64),                   -- e.g. fan_outlet_A, room_reference
    installed_at DATE,
    status       ENUM('online', 'offline', 'maintenance') NOT NULL DEFAULT 'online'
);

CREATE TABLE IF NOT EXISTS project_device (      -- projects <-> devices is many-to-many
    project_id INT NOT NULL,
    device_id  INT NOT NULL,
    PRIMARY KEY (project_id, device_id),
    FOREIGN KEY (project_id) REFERENCES project(id),
    FOREIGN KEY (device_id)  REFERENCES device(id)
);

CREATE TABLE IF NOT EXISTS digit (               -- sensor readings, one row per sample
    id          BIGINT AUTO_INCREMENT PRIMARY KEY,
    device_id   INT      NOT NULL,
    temperature FLOAT    NOT NULL,               -- degrees Celsius
    humidity    FLOAT    NOT NULL,               -- % RH
    battery_mv  INT,
    time        DATETIME NOT NULL,
    INDEX idx_device_time (device_id, time)
);

CREATE TABLE IF NOT EXISTS warning (             -- alarms from the ML layer and the camera
    id            BIGINT AUTO_INCREMENT PRIMARY KEY,
    source        ENUM('sensor', 'camera', 'model') NOT NULL,
    level         ENUM('info', 'warning', 'critical') NOT NULL,
    message       VARCHAR(255) NOT NULL,
    device_id     INT,
    snapshot_path VARCHAR(255),
    time          DATETIME NOT NULL,
    acknowledged  BOOLEAN NOT NULL DEFAULT FALSE,
    INDEX idx_time (time)
);
