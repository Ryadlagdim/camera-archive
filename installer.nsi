; Installateur Windows de l'archive camera.
; Installation par utilisateur, sans droits administrateur.

!include "MUI2.nsh"

Name "Archive caméra"
OutFile "camera-archive-installateur.exe"
InstallDir "$LOCALAPPDATA\Archive camera"
RequestExecutionLevel user
Unicode true

!define MUI_ABORTWARNING

!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_LANGUAGE "French"

Section "Archive caméra" SectionPrincipal
  SetOutPath "$INSTDIR"
  File "dist\camera-archive.exe"
  File "dist\ffmpeg.exe"
  File "dist\ffprobe.exe"
  File "dist\onnxruntime.dll"
  File "dist\yolov8n.onnx"
  File "dist\osnet_ain_x1_0.onnx"
  File "dist\README.md"

  CreateDirectory "$SMPROGRAMS\Archive caméra"
  CreateShortcut "$SMPROGRAMS\Archive caméra\Archive caméra.lnk" "$INSTDIR\camera-archive.exe"
  CreateShortcut "$DESKTOP\Archive caméra.lnk" "$INSTDIR\camera-archive.exe"
  WriteUninstaller "$INSTDIR\desinstaller.exe"

  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ArchiveCamera" "DisplayName" "Archive caméra"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ArchiveCamera" "UninstallString" "$INSTDIR\desinstaller.exe"
SectionEnd

Section "Uninstall"
  Delete "$INSTDIR\camera-archive.exe"
  Delete "$INSTDIR\ffmpeg.exe"
  Delete "$INSTDIR\ffprobe.exe"
  Delete "$INSTDIR\onnxruntime.dll"
  Delete "$INSTDIR\yolov8n.onnx"
  Delete "$INSTDIR\osnet_ain_x1_0.onnx"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\index.db"
  Delete "$INSTDIR\desinstaller.exe"
  RMDir /r "$INSTDIR\vignettes"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\Archive caméra\Archive caméra.lnk"
  RMDir "$SMPROGRAMS\Archive caméra"
  Delete "$DESKTOP\Archive caméra.lnk"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ArchiveCamera"
SectionEnd
