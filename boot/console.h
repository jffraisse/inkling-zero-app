#ifndef INK_CONSOLE_H
#define INK_CONSOLE_H

void console_init(void);
void console_putc(char c);
void console_write(const char *s);
void console_write_hex64(unsigned long long v);
void console_write_dec(unsigned long v);

/* 0 = serial only (logs) ; 1 = serial + VGA text (default). */
void console_set_vga(int enabled);
int console_vga_enabled(void);
void console_vga_clear(unsigned char color);

#endif
