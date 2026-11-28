// Native .Call routine table and DLL registration for frailtynew3.
#include "fhl_core_cpp.h"
#include "fhl_native_api_cpp.h"
#include <R_ext/Rdynload.h>

#define FHL_CALL_ENTRY(name, fn, nargs) \
    { name, reinterpret_cast<DL_FUNC>(reinterpret_cast<void (*)(void)>(&fn)), nargs }

static const R_CallMethodDef fhl_calls[] = {
    /* Cox Frailty Models */
    FHL_CALL_ENTRY("fhl_fit_cox_gamma",       fhl_fit_cox_gamma,       18),
    FHL_CALL_ENTRY("fhl_fit_cox_normal",      fhl_fit_cox_normal,      17),
    FHL_CALL_ENTRY("fhl_fit_cox_ar1",         fhl_fit_cox_ar1,         17),

    /* Competing Risks */
    FHL_CALL_ENTRY("fhl_fit_competing_risks", fhl_fit_competing_risks, 17),
    FHL_CALL_ENTRY("fhl_fit_subhazard_null",  fhl_fit_subhazard_null,   6),

    /* Mixed-Effects AFT Models */
    FHL_CALL_ENTRY("fhl_fit_aft_1re",         fhl_fit_aft_1re,          8),
    FHL_CALL_ENTRY("fhl_fit_aft_2re",         fhl_fit_aft_2re,         10),

    /* Joint Models */
    FHL_CALL_ENTRY("fhl_fit_jm_cox1",         fhl_fit_jm_cox1,         13),
    FHL_CALL_ENTRY("fhl_fit_jm_cox2",         fhl_fit_jm_cox2,         20),
    FHL_CALL_ENTRY("fhl_fit_jm_frailty",      fhl_fit_jm_frailty,      17),

    /* Variable Selection */
    FHL_CALL_ENTRY("fhl_fit_vs_1re",          fhl_fit_vs_1re,          12),
    FHL_CALL_ENTRY("fhl_fit_vs_2re",          fhl_fit_vs_2re,          11),

    {NULL, NULL, 0}
};

#undef FHL_CALL_ENTRY

extern "C" void R_init_frailtynew3(DllInfo *dll) {
    R_registerRoutines(dll, NULL, fhl_calls, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
