/* Tiny 32-bit Direct3D 9 benchmark for wine: d3dtest.exe MODE DRAWS VSYNC SECONDS
 *   MODE up      : DRAWS x DrawPrimitiveUP per frame (old-game style immediate vertex data)
 *        vb      : DRAWS x dynamic vertex-buffer Lock(NOOVERWRITE/DISCARD)+Draw per frame
 *        present : clear + present only
 * Prints frames per second once a second and the average at the end. */
#define COBJMACROS
#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float x, y, z, rhw; DWORD c; } V;
#define FVF (D3DFVF_XYZRHW | D3DFVF_DIFFUSE)
#define TRIS 50
#define VB_VERTS (64 * 1024)

static LRESULT CALLBACK wp(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcA(h, m, w, l);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "up";
    int draws = argc > 2 ? atoi(argv[2]) : 300;
    int vsync = argc > 3 ? atoi(argv[3]) : 0;
    double secs = argc > 4 ? atof(argv[4]) : 8.0;
    WNDCLASSA wc = {0};
    wc.lpfnWndProc = wp; wc.hInstance = GetModuleHandleA(0); wc.lpszClassName = "d3dt";
    RegisterClassA(&wc);
    HWND hw = CreateWindowA("d3dt", "d3d9 test", WS_OVERLAPPEDWINDOW | WS_VISIBLE, 0, 0, 1024, 768, 0, 0, wc.hInstance, 0);
    IDirect3D9 *d = Direct3DCreate9(D3D_SDK_VERSION);
    if (!d) { printf("Direct3DCreate9 failed\n"); return 1; }
    D3DADAPTER_IDENTIFIER9 id;
    IDirect3D9_GetAdapterIdentifier(d, 0, 0, &id);
    printf("adapter: %s | mode %s draws %d vsync %d\n", id.Description, mode, draws, vsync);
    D3DPRESENT_PARAMETERS pp = {0};
    pp.Windowed = TRUE; pp.SwapEffect = D3DSWAPEFFECT_DISCARD; pp.BackBufferFormat = D3DFMT_UNKNOWN;
    pp.hDeviceWindow = hw; pp.PresentationInterval = vsync ? D3DPRESENT_INTERVAL_ONE : D3DPRESENT_INTERVAL_IMMEDIATE;
    IDirect3DDevice9 *dev = NULL;
    HRESULT hr = IDirect3D9_CreateDevice(d, D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hw, D3DCREATE_HARDWARE_VERTEXPROCESSING, &pp, &dev);
    if (FAILED(hr)) hr = IDirect3D9_CreateDevice(d, D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hw, D3DCREATE_SOFTWARE_VERTEXPROCESSING, &pp, &dev);
    if (FAILED(hr)) { printf("CreateDevice failed %lx\n", (unsigned long)hr); return 1; }
    IDirect3DVertexBuffer9 *vb = NULL;
    IDirect3DDevice9_CreateVertexBuffer(dev, VB_VERTS * sizeof(V), D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY, FVF, D3DPOOL_DEFAULT, &vb, 0);
    IDirect3DDevice9_SetFVF(dev, FVF);
    IDirect3DDevice9_SetRenderState(dev, D3DRS_LIGHTING, FALSE);
    IDirect3DDevice9_SetRenderState(dev, D3DRS_CULLMODE, D3DCULL_NONE);
    static V tmp[TRIS * 3];
    LARGE_INTEGER f, t0, t1, tlast;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t0); tlast = t0;
    int frames = 0, total = 0; UINT off = 0; MSG msg;
    for (;;) {
        while (PeekMessageA(&msg, 0, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageA(&msg); }
        IDirect3DDevice9_Clear(dev, 0, 0, D3DCLEAR_TARGET, 0xff202040, 1.0f, 0);
        IDirect3DDevice9_BeginScene(dev);
        if (mode[0] != 'p') {
            for (int i = 0; i < draws; i++) {
                for (int k = 0; k < TRIS * 3; k++) {
                    tmp[k].x = (float)((i * 37 + k * 13) % 1024); tmp[k].y = (float)((i * 53 + k * 7 + total) % 768);
                    tmp[k].z = 0.5f; tmp[k].rhw = 1.0f; tmp[k].c = 0xff000000u | (DWORD)(i * 2654435761u);
                }
                if (mode[0] == 'u') {
                    IDirect3DDevice9_DrawPrimitiveUP(dev, D3DPT_TRIANGLELIST, TRIS, tmp, sizeof(V));
                } else {
                    void *p; DWORD fl = D3DLOCK_NOOVERWRITE; UINT sz = sizeof(tmp);
                    if (off + sz > VB_VERTS * sizeof(V)) { off = 0; fl = D3DLOCK_DISCARD; }
                    IDirect3DVertexBuffer9_Lock(vb, off, sz, &p, fl); memcpy(p, tmp, sz); IDirect3DVertexBuffer9_Unlock(vb);
                    IDirect3DDevice9_SetStreamSource(dev, 0, vb, 0, sizeof(V));
                    IDirect3DDevice9_DrawPrimitive(dev, D3DPT_TRIANGLELIST, off / sizeof(V), TRIS);
                    off += sz;
                }
            }
        }
        IDirect3DDevice9_EndScene(dev);
        IDirect3DDevice9_Present(dev, 0, 0, 0, 0);
        frames++; total++;
        QueryPerformanceCounter(&t1);
        double dt = (double)(t1.QuadPart - tlast.QuadPart) / f.QuadPart;
        if (dt >= 1.0) { printf("fps %.1f\n", frames / dt); fflush(stdout); frames = 0; tlast = t1; }
        if ((double)(t1.QuadPart - t0.QuadPart) / f.QuadPart > secs) break;
    }
    printf("avg %.1f fps\n", total / ((double)(t1.QuadPart - t0.QuadPart) / f.QuadPart));
    fflush(stdout);
    return 0;
}
