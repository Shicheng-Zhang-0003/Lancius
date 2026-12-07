#ifndef LANCIUS_2M2_BUS_H
#define LANCIUS_2M2_BUS_H

#include "isa.h"

#define BUS_DATA_WIDTH (BATCH_ELEMS * sizeof(double))

typedef struct {
    double  data[BATCH_SIZE][FEAT_DIM];
    int     valid;
    int     source;     /* component ID that drove the bus */
    int     dest;       /* component ID meant to receive */
} data_bus_t;

typedef struct {
    uint32_t addr;
    int      valid;
    int      read_write; /* 1 = read, 0 = write */
} address_bus_t;

typedef struct {
    int      operation;  /* 0=none, 1=verify, 2=load, 3=store, 4=halt */
    int      alu_family; /* -1 = none */
    int      alu_clone;  /* -1 = any */
    int      clock_enable;
    int      reset;
} control_bus_t;

typedef struct {
    data_bus_t    data;
    address_bus_t address;
    control_bus_t control;
} bus_system_t;

/* Bus operations */
void bus_init(bus_system_t *bus);
void bus_reset(bus_system_t *bus);

/* Data bus */
void bus_data_drive(bus_system_t *bus, const double *data, int source, int dest);
int  bus_data_read(bus_system_t *bus, int dest, double *out_data);

/* Address bus */
void bus_addr_drive(bus_system_t *bus, uint32_t addr, int read_write);
int  bus_addr_read(bus_system_t *bus, uint32_t *out_addr, int *out_rw);

/* Control bus */
void bus_ctrl_drive(bus_system_t *bus, int operation, int alu_family, int alu_clone, int clock_enable);
int  bus_ctrl_read(bus_system_t *bus, int *out_op, int *out_fam, int *out_clone, int *out_clk);

#endif /* LANCIUS_2M2_BUS_H */