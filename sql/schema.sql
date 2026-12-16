-- OPTIONAL: the app creates this table automatically on start-up.
-- Use this file only if you prefer to prepare MySQL yourself.

CREATE DATABASE IF NOT EXISTS rca_system CHARACTER SET utf8mb4;
USE rca_system;

CREATE TABLE IF NOT EXISTS upload_history (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    file_name   VARCHAR(255) NOT NULL,          -- original name shown in the UI
    stored_name VARCHAR(300) NOT NULL,          -- safe on-disk name (<hash>_<name>)
    file_hash   VARCHAR(64)  NOT NULL UNIQUE,   -- SHA-256: identical files are de-duplicated
    file_size   BIGINT       NOT NULL DEFAULT 0,
    uploaded_at DATETIME     NOT NULL,
    n_rows      INT          NOT NULL DEFAULT 0,
    revenue     DOUBLE NULL,
    cost        DOUBLE NULL,
    profit      DOUBLE NULL
) CHARACTER SET utf8mb4;

-- Recommended: a dedicated least-privilege user instead of root
-- CREATE USER 'rca_user'@'%' IDENTIFIED BY 'CHANGE_ME';
-- GRANT SELECT, INSERT, UPDATE, DELETE ON rca_system.* TO 'rca_user'@'%';
