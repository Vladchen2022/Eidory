"""Keep the optional Google Vision credential out of the library database."""
import ctypes as C
from functools import lru_cache
import os
import sys


_SERVICE = b'local.eidory.google-cloud-vision'
_ACCOUNT = b'web-hd-search'
_NOT_FOUND = -25300


def environment_key():
    return (os.environ.get('GOOGLE_CLOUD_VISION_API_KEY') or os.environ.get('GOOGLE_VISION_API_KEY') or '').strip()


@lru_cache(maxsize=1)
def _frameworks():
    if sys.platform != 'darwin':
        raise ValueError('此系统不支持 Mac 钥匙串。')
    security = C.CDLL('/System/Library/Frameworks/Security.framework/Security')
    core = C.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
    ptr, length, chars = C.c_void_p, C.c_uint32, C.c_char_p
    for name, args in (
        ('SecKeychainFindGenericPassword', [ptr, length, chars, length, chars, C.POINTER(length), C.POINTER(ptr), C.POINTER(ptr)]),
        ('SecKeychainAddGenericPassword', [ptr, length, chars, length, chars, length, chars, C.POINTER(ptr)]),
        ('SecKeychainItemModifyAttributesAndData', [ptr, ptr, length, chars]),
        ('SecKeychainItemFreeContent', [ptr, ptr]),
        ('SecKeychainItemDelete', [ptr]),
    ):
        method = getattr(security, name)
        method.argtypes, method.restype = args, C.c_int32
    core.CFRelease.argtypes, core.CFRelease.restype = [ptr], None
    return security, core


def _check(status):
    if status:
        raise ValueError(f'无法访问 Mac 钥匙串（{status}）。请检查钥匙串是否已解锁，以及 Eidory 是否获准访问。')


def has_saved_key():
    if sys.platform != 'darwin':
        return False
    security, _ = _frameworks()
    status = security.SecKeychainFindGenericPassword(
        None, len(_SERVICE), _SERVICE, len(_ACCOUNT), _ACCOUNT, None, None, None)
    if status == _NOT_FOUND:
        return False
    _check(status)
    return True


def vision_key():
    if key := environment_key():
        return key
    if sys.platform != 'darwin':
        return ''
    security, _ = _frameworks()
    length, value = C.c_uint32(), C.c_void_p()
    status = security.SecKeychainFindGenericPassword(
        None, len(_SERVICE), _SERVICE, len(_ACCOUNT), _ACCOUNT, C.byref(length), C.byref(value), None)
    if status == _NOT_FOUND:
        return ''
    _check(status)
    try:
        return C.string_at(value, length.value).decode('utf-8')
    finally:
        security.SecKeychainItemFreeContent(None, value)


def set_saved_key(key):
    security, core = _frameworks()
    item = C.c_void_p()
    status = security.SecKeychainFindGenericPassword(
        None, len(_SERVICE), _SERVICE, len(_ACCOUNT), _ACCOUNT, None, None, C.byref(item))
    if status == _NOT_FOUND:
        if key:
            data = key.encode('utf-8')
            _check(security.SecKeychainAddGenericPassword(
                None, len(_SERVICE), _SERVICE, len(_ACCOUNT), _ACCOUNT, len(data), data, None))
        return
    _check(status)
    try:
        if key:
            data = key.encode('utf-8')
            _check(security.SecKeychainItemModifyAttributesAndData(item, None, len(data), data))
        else:
            _check(security.SecKeychainItemDelete(item))
    finally:
        core.CFRelease(item)
