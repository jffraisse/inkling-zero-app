#ifndef INK_SHMUP_H
#define INK_SHMUP_H

#ifdef __cplusplus
extern "C" {
#endif

/* Freestanding VGA-text shmup (80×25). Returns frames simulated.
 * mode: 0 = interactive (serial/PS2 until q/Esc)
 *       1 = smoke bot (auto-play, exits after ~smoke_frames)
 */
int ink_shmup_run(int mode, int smoke_frames);

#ifdef __cplusplus
}
#endif
#endif
