#include "bus.h"

#include <string.h>

void bus_init(bus_system_t *bus) {
    bus_reset(bus);
}

void bus_reset(bus_system_t *bus) {
    memset(&bus->data, 0, sizeof(bus->data));
    memset(&bus->address, 0, sizeof(bus->address));
    memset(&bus->control, 0, sizeof(bus->control));
    bus->control.alu_family = -1;
    bus->control.alu_clone = -1;
}

void bus_data_drive(bus_system_t *bus, const double *data, int source, int dest) {
    if (!data) return;
    memcpy(bus->data.data, data, BUS_DATA_WIDTH);
    bus->data.valid = 1;
    bus->data.source = source;
    bus->data.dest = dest;
}

int bus_data_read(bus_system_t *bus, int dest, double *out_data) {
    if (!bus->data.valid) return 0;
    if (bus->data.dest != dest && bus->data.dest != -1) return 0;
    memcpy(out_data, bus->data.data, BUS_DATA_WIDTH);
    bus->data.valid = 0;
    bus->data.source = -1;
    bus->data.dest = -1;
    return 1;
}

void bus_addr_drive(bus_system_t *bus, uint32_t addr, int read_write) {
    bus->address.addr = addr;
    bus->address.valid = 1;
    bus->address.read_write = read_write;
}

int bus_addr_read(bus_system_t *bus, uint32_t *out_addr, int *out_rw) {
    if (!bus->address.valid) return 0;
    if (out_addr) *out_addr = bus->address.addr;
    if (out_rw) *out_rw = bus->address.read_write;
    bus->address.valid = 0;
    return 1;
}

void bus_ctrl_drive(bus_system_t *bus, int operation, int alu_family, int alu_clone, int clock_enable) {
    bus->control.operation = operation;
    bus->control.alu_family = alu_family;
    bus->control.alu_clone = alu_clone;
    bus->control.clock_enable = clock_enable;
}

int bus_ctrl_read(bus_system_t *bus, int *out_op, int *out_fam, int *out_clone, int *out_clk) {
    if (!bus->control.clock_enable && bus->control.operation == 0) return 0;
    if (out_op) *out_op = bus->control.operation;
    if (out_fam) *out_fam = bus->control.alu_family;
    if (out_clone) *out_clone = bus->control.alu_clone;
    if (out_clk) *out_clk = bus->control.clock_enable;
    bus->control.operation = 0;
    bus->control.alu_family = -1;
    bus->control.alu_clone = -1;
    bus->control.clock_enable = 0;
    return 1;
}