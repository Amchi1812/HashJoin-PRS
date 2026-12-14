#pragma once

#include <cstdint>
#include <compare>
#include <memory>
#include <new>
#include <utility>
#include <vector>

struct Tuple {
    int64_t id;
    int64_t key;
    int64_t payload;

    bool operator==(const Tuple& other) const = default;
};

struct JoinResult {
    int64_t r_id;
    int64_t r_payload;
    int64_t s_id;
    int64_t s_payload;

    auto operator<=>(const JoinResult&) const = default;
};

// Alokator koji pri resize() NE popunjava nove elemente nulama (default-init
// umjesto value-init). Za JoinResult (obican struct od 4 broja) to znaci da
// resize(n) samo rezervise memoriju, a stranice se fizicki dodijele tek kad ih
// niti prvi put upisu, i to paralelno. push_back i ostalo radi kao obicno.
template <class T>
struct NoInitAllocator : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAllocator<U>; };
    NoInitAllocator() noexcept = default;
    template <class U> NoInitAllocator(const NoInitAllocator<U>&) noexcept {}
    template <class U> void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args> void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};

// Tip rezultata svih join varijanti.
using JoinResults = std::vector<JoinResult, NoInitAllocator<JoinResult>>;