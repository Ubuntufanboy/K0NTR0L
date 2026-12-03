/* 32-bit D3D9 + DirectInput8 test window for wine: does K0NTR0L's capture see it, and do its keys arrive?
 *   keytest.exe SECONDS
 * Window title "K0 keytest". Logs every key seen as a window message (WM_KEYDOWN) and through DirectInput8
 * (the keyboard API most DX9-era games use). The window colour changes while any key is held. */
#define COBJMACROS
#define DIRECTINPUT_VERSION 0x0800
#include <windows.h>
#include <d3d9.h>
#include <dinput.h>
#include <stdio.h>
#include <stdlib.h>

static LRESULT CALLBACK wp(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_KEYDOWN && !(l & (1 << 30))) { printf("WM_KEYDOWN vk=0x%02x\n", (unsigned)w); fflush(stdout); }
    if (m == WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcA(h, m, w, l);
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 30.0;
    WNDCLASSA wc = {0};
    wc.lpfnWndProc = wp; wc.hInstance = GetModuleHandleA(0); wc.lpszClassName = "k0kt";
    RegisterClassA(&wc);
    HWND hw = CreateWindowA("k0kt", "K0 keytest", WS_OVERLAPPEDWINDOW | WS_VISIBLE, 100, 100, 800, 600, 0, 0, wc.hInstance, 0);
    IDirect3D9 *d = Direct3DCreate9(D3D_SDK_VERSION);
    D3DADAPTER_IDENTIFIER9 id;
    IDirect3D9_GetAdapterIdentifier(d, 0, 0, &id);
    printf("adapter: %s\n", id.Description); fflush(stdout);
    D3DPRESENT_PARAMETERS pp = {0};
    pp.Windowed = TRUE; pp.SwapEffect = D3DSWAPEFFECT_DISCARD; pp.BackBufferFormat = D3DFMT_UNKNOWN;
    pp.hDeviceWindow = hw; pp.PresentationInterval = D3DPRESENT_INTERVAL_ONE;
    IDirect3DDevice9 *dev = NULL;
    if (FAILED(IDirect3D9_CreateDevice(d, D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hw, D3DCREATE_HARDWARE_VERTEXPROCESSING, &pp, &dev))) {
        printf("CreateDevice failed\n"); return 1;
    }
    IDirectInput8A *di = NULL; IDirectInputDevice8A *kb = NULL;
    if (FAILED(DirectInput8Create(wc.hInstance, DIRECTINPUT_VERSION, &IID_IDirectInput8A, (void **)&di, NULL)) ||
        FAILED(IDirectInput8_CreateDevice(di, &GUID_SysKeyboard, &kb, NULL))) {
        printf("DirectInput8 failed\n"); return 1;
    }
    IDirectInputDevice8_SetDataFormat(kb, &c_dfDIKeyboard);
    IDirectInputDevice8_SetCooperativeLevel(kb, hw, DISCL_FOREGROUND | DISCL_NONEXCLUSIVE);
    BYTE prev[256] = {0}, st[256];
    DWORD t0 = GetTickCount(); MSG msg; int frame = 0;
    while ((GetTickCount() - t0) / 1000.0 < secs) {
        while (PeekMessageA(&msg, 0, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageA(&msg); }
        int any = 0;
        if (FAILED(IDirectInputDevice8_GetDeviceState(kb, sizeof(st), st))) {
            IDirectInputDevice8_Acquire(kb); memset(st, 0, sizeof(st));
        }
        for (int i = 0; i < 256; i++) {
            if ((st[i] & 0x80) && !(prev[i] & 0x80)) { printf("DINPUT down scancode=0x%02x\n", i); fflush(stdout); }
            if (st[i] & 0x80) any = 1;
            prev[i] = st[i];
        }
        DWORD c = any ? 0xffe0c020 : (0xff000000 | ((frame * 2) & 0xff) << 8 | 0x40);
        IDirect3DDevice9_Clear(dev, 0, 0, D3DCLEAR_TARGET, c, 1.0f, 0);
        IDirect3DDevice9_Present(dev, 0, 0, 0, 0);
        frame++;
    }
    printf("frames %d\n", frame); fflush(stdout);
    return 0;
}
