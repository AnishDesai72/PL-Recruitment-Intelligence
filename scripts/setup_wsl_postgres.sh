#!/usr/bin/env bash
set -e

echo "Starting PostgreSQL service..."
service postgresql start

echo "Configuring PostgreSQL user and database..."
su - postgres -c "psql << 'EOF'
DO \$\$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'recruitment_user') THEN
        CREATE USER recruitment_user WITH PASSWORD 'recruitment_pass' SUPERUSER;
    END IF;
END \$\$;
EOF"

su - postgres -c "psql -tc \"SELECT 1 FROM pg_database WHERE datname = 'recruitment_db'\" | grep -q 1 || psql -c \"CREATE DATABASE recruitment_db OWNER recruitment_user;\""

# Ensure postgres listens on all addresses and pg_hba trusts md5/scram
PG_CONF=$(find /etc/postgresql/16/main -name "postgresql.conf")
PG_HBA=$(find /etc/postgresql/16/main -name "pg_hba.conf")

echo "listen_addresses = '*'" >> "$PG_CONF"
echo "host all all 0.0.0.0/0 md5" >> "$PG_HBA"
echo "host all all 127.0.0.1/32 trust" >> "$PG_HBA"
echo "host all all ::1/128 trust" >> "$PG_HBA"

service postgresql restart
service postgresql status
echo "PostgreSQL 16 is live and ready!"
