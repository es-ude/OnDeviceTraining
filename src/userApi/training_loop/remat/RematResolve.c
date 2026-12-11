#define SOURCE_FILE "REMAT_RESOLVE"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "Common.h"
#include "Model.h"
#include "RematCheck.h"
#include "RematPlan.h"
#include "RematScheduler.h"

size_t rematCheckNumWires(const rematScheduler_t *s) {
    if (s->fns == NULL || s->wires == NULL || s->plan == NULL) {
        PRINT_ERROR("rematCheckNumWires: scheduler not initialised (never initialised, or "
                    "deinitialised)");
        exit(1);
    }
    return s->wires->numWires;
}

void rematResolveInit(rematCheck_t *c, rematScheduler_t *s, const model_t *m, rematMode_t mode) {
    (void)rematCheckNumWires(s);
    *c = (rematCheck_t){.sched = s, .mode = mode, .m = m};
}

void rematResolveStep(const rematCheck_t *c, const rematStep_t *st, rematOperands_t *ops) {
    rematStepOperands(c->sched->wires, rematPlanProgram(c->sched->plan, c->mode), st, ops);
}
